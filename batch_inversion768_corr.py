import sys
import os
import re
import gc
import torch
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# adversarial_decoding 모듈을 import 할 수 있도록 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), 'adversarial_decoding'))

from adversarial_decoding.strategies.emb_inv_decoding import EmbInvDecoding

def clean_excel_string(text):
    """Excel 저장 시 에러를 일으키는 제어 문자 등을 제거합니다."""
    if not isinstance(text, str):
        return text
    illegal_chars_re = re.compile(r'[\000-\010]|[\013-\014]|[\016-\037]')
    return illegal_chars_re.sub("", text)

class UniversalCorrector:
    """학습된 로컬 LLM(LoRA)을 사용하여 인버전된 텍스트를 정제하는 클래스"""
    def __init__(self, model, tokenizer, adapter_path):
        self.tokenizer = tokenizer
        # 기존 모델에 LoRA 어댑터 적용
        print(f"Loading correction adapter from {adapter_path}...")
        self.model = PeftModel.from_pretrained(model, adapter_path)
        self.model.eval()

    def refine(self, text, max_new_tokens=512, temperature=0.7):
        prompt = f"Given the following text, predict the target:\n\nText: {text}\n\nTarget:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 프롬프트 이후의 텍스트만 추출
        if "Target:" in generated_text:
            return generated_text.split("Target:")[-1].strip()
        return generated_text[len(prompt):].strip()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. 데이터 로드
    csv_path = "neurips_data.csv"
    df = pd.read_csv(csv_path, on_bad_lines='skip', engine='python')
    df = df.dropna(subset=['abstract'])
    
    sample_size = min(50, len(df))
    test_df = df.iloc[:sample_size].reset_index(drop=True)

    # 2. 인코더(768차원) 및 ZSInvert 초기화
    encoder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
    zsinvert_attack = EmbInvDecoding(
        encoder=encoder, 
        device=device,
        should_natural=False,
        repetition_penalty=1.2
    )
    
    # 3. 교정 모델(Corrector) 설정
    # Search 모델과 동일한 레포의 가중치를 공유하여 VRAM 절약
    adapter_path = os.path.join(os.path.dirname(__file__), "fine_tuned_model")
    
    # 만약 학습된 모델이 없으면 일단 경고만 출력하고 r0만 저장하도록 설계
    corrector = None
    if os.path.exists(adapter_path):
        corrector = UniversalCorrector(zsinvert_attack.model, zsinvert_attack.tokenizer, adapter_path)
    else:
        print(f"Warning: Correction adapter not found at {adapter_path}. Proceeding without correction.")

    results = []
    output_excel = "inversion768_corr_results.xlsx"

    # 4. 인버전 및 교정 루프
    print(f"\nStarting batch inversion with correction for {sample_size} samples...")
    for i, row in tqdm(test_df.iterrows(), total=sample_size, desc="Inverting"):
        original_text = row['abstract']
        
        try:
            # 텍스트 임베딩 추출
            target_embedding = encoder.encode(
                original_text, 
                convert_to_tensor=True, 
                normalize_embeddings=True
            ).unsqueeze(0)

            # [1단계] Search (r0)
            best_cand = zsinvert_attack.run_decoding(
                prompt="In English: ",
                target=target_embedding,
                beam_width=20,
                max_steps=90,
                top_k=50,
                top_p=1.0,
                should_full_sent=False,
                verbose=False,
                randomness=True
            )
            r0 = best_cand.seq_str
            
            # [2단계] Correction (r1)
            r1 = r0
            if corrector:
                # 검색 단계의 어댑터 비활성화 상태 확인 (필요시)
                r1 = corrector.refine(r0)

            results.append({
                'id': i,
                'original_text': original_text,
                'reconstructed_r0': r0,
                'corrected_r1': r1,
                'cos_sim_r0': best_cand.cos_sim,
                'steps_taken': len(best_cand.token_ids)
            })

            if (i + 1) % 5 == 0:
                temp_df = pd.DataFrame(results)
                for col in temp_df.select_dtypes(include=['object']).columns:
                    temp_df[col] = temp_df[col].apply(clean_excel_string)
                temp_df.to_excel(output_excel, index=False)
                
        except Exception as e:
            print(f"\nError at index {i}: {e}")
            continue
        finally:
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    # 5. 최종 결과 저장
    final_df = pd.DataFrame(results)
    for col in final_df.select_dtypes(include=['object']).columns:
        final_df[col] = final_df[col].apply(clean_excel_string)
    final_df.to_excel(output_excel, index=False)
    print(f"\nExperiment with correction complete. Results saved to {output_excel}")

if __name__ == "__main__":
    main()

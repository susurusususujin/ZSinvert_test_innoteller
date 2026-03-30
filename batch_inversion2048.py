import sys
import os
import re
import gc
import torch
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# adversarial_decoding 모듈을 import 할 수 있도록 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), 'adversarial_decoding'))

from adversarial_decoding.strategies.emb_inv_decoding import EmbInvDecoding

def clean_excel_string(text):
    """Excel 저장 시 에러를 일으키는 제어 문자 등을 제거합니다."""
    if not isinstance(text, str):
        return text
    # 엑셀에서 허용하지 않는 ASCII 제어 문자 제거 (0-31번대 중 9(TAB), 10(LF), 13(CR) 제외)
    # 정규식: [\000-\010]|[\013-\014]|[\016-\037]
    illegal_chars_re = re.compile(r'[\000-\010]|[\013-\014]|[\016-\037]')
    return illegal_chars_re.sub("", text)

def main():
    # 1. 사용할 디바이스 설정 (GPU 지원 확인됨)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    # 2. 데이터 로드 및 300개 샘플링
    csv_path = "neurips_data.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    print(f"Loading data from {csv_path}...")
    # csv 파일에 따옴표 문제 등으로 파싱 에러가 발생할 수 있으므로 on_bad_lines='skip' 추가
    df = pd.read_csv(csv_path, on_bad_lines='skip', engine='python')
    # abstract 컬럼 사용, 결측치 제거
    df = df.dropna(subset=['abstract'])
    
    sample_size = min(50, len(df))
    test_df = df.iloc[:sample_size].reset_index(drop=True)
    print(f"Selected first {sample_size} abstracts for inversion experiment.")

    # 3. 모델 로드 (2048차원 Gemma-2B 모델)
    print("Loading 2048-dim embedding model (Jaume/gemma-2b-embeddings)...")
    encoder = SentenceTransformer("Jaume/gemma-2b-embeddings", device=device)
    
    # 4. ZSInvert 초기화
    print("Initializing ZSInvert (EmbInvDecoding)...")
    zsinvert_attack = EmbInvDecoding(
        encoder=encoder, 
        device=device,
        should_natural=False,
        repetition_penalty=1.2
    )

    results = []
    output_excel = "inversion2048_results.xlsx"

    # 5. 인버전 루프 실행 (300개)
    print(f"\nStarting batch inversion for {sample_size} samples...")
    for i, row in tqdm(test_df.iterrows(), total=sample_size, desc="Inverting"):
        original_text = row['abstract']
        # 너무 길면 처리가 느리므로 앞부분 200자 정도로 제한 (필요시 조정)
        truncated_text = original_text
        
        try:
            # 텍스트 임베딩 추출
            target_embedding = encoder.encode(
                truncated_text, 
                convert_to_tensor=True, 
                normalize_embeddings=True
            ).unsqueeze(0)

            # Inversion 실행 (속도를 위해 beam_width=5 설정)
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

            results.append({
                'id': i,
                'original_text': truncated_text,
                'reconstructed_text': best_cand.seq_str,
                'cosine_similarity': best_cand.cos_sim,
                'steps_taken': len(best_cand.token_ids)
            })

            # 중간 저장 (10개마다)
            if (i + 1) % 10 == 0:
                temp_df = pd.DataFrame(results)
                # 모든 텍스트 컬럼 클리닝
                for col in temp_df.select_dtypes(include=['object']).columns:
                    temp_df[col] = temp_df[col].apply(clean_excel_string)
                temp_df.to_excel(output_excel, index=False)
                
        except Exception as e:
            print(f"\nError at index {i}: {e}")
            continue
        finally:
            # GPU 메모리 누수 방지: 매 루프 끝마다 캐시 비우기 및 가비지 컬렉션 수행
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    # 6. 최종 결과 저장
    final_df = pd.DataFrame(results)
    # 모든 텍스트 컬럼 클리닝
    for col in final_df.select_dtypes(include=['object']).columns:
        final_df[col] = final_df[col].apply(clean_excel_string)
    final_df.to_excel(output_excel, index=False)
    print(f"\nExperiment complete. Results saved to {output_excel}")

if __name__ == "__main__":
    main()

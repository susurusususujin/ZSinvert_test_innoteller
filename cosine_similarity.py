import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
import os

def calculate_cosine_similarity():
    # 파일별 사용된 모델 매핑
    file_model_map = {
        "inversion768_results.xlsx": "sentence-transformers/all-mpnet-base-v2",
        "inversion1024_results.xlsx": "thenlper/gte-large",
        "inversion2048_results.xlsx": "Jaume/gemma-2b-embeddings",
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    for file_name, model_name in file_model_map.items():
        if not os.path.exists(file_name):
            print(f"Skipping {file_name}: File not found.")
            continue

        print(f"\nProcessing {file_name} with model {model_name}...")
        
        # 엑셀 로드
        df = pd.read_excel(file_name)
        
        # 사용할 컬럼 확인
        target_col = 'reconstructed_text'
        if 'corrected_r1' in df.columns:
            target_col = 'corrected_r1'
        elif 'reconstructed_r0' in df.columns:
             target_col = 'reconstructed_r0'
        
        if 'original_text' not in df.columns or target_col not in df.columns:
            print(f"Columns missing in {file_name}. Skipping.")
            continue

        # 모델 로드
        model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
        
        # 유사도 계산
        similarities = []
        for _, row in df.iterrows():
            orig = str(row['original_text'])
            recon = str(row[target_col])
            
            emb1 = model.encode(orig, convert_to_tensor=True)
            emb2 = model.encode(recon, convert_to_tensor=True)
            
            cos_sim = util.cos_sim(emb1, emb2).item()
            similarities.append(cos_sim)
        
        # 결과 저장
        df['calculated_cos_sim'] = similarities
        output_name = file_name.replace(".xlsx", "_with_sim.xlsx")
        df.to_excel(output_name, index=False)
        
        avg_sim = sum(similarities) / len(similarities)
        print(f"Finished {file_name}. Average Similarity: {avg_sim:.4f}")
        print(f"Saved to {output_name}")

if __name__ == "__main__":
    calculate_cosine_similarity()

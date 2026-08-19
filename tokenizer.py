import os
import time
from multiprocessing import Pool, cpu_count
# pyrefly: ignore [missing-import]
import jieba
# pyrefly: ignore [missing-import]
import jieba.posseg as pseg
import pandas as pd

INPUT_FILE = "data/ptt_data_cleaned.csv"
OUTPUT_FILE = "data/ptt_data_tokenized.csv"
SAMPLE_FILE = "data/ptt_data_tokenized_sample.csv"

# 停用詞性
STOP_POS = {"p", "c", "u", "d", "e", "w", "r", "y", "m", "q", "o", "t", "x"}


def init_worker():
    """每個子行程啟動時載入字典"""
    jieba.set_dictionary("dict.txt")


def tokenize_text(text):
    """單句斷詞與詞性過濾"""
    if not isinstance(text, str):
        return ""
    
    # HMM=False 可以再大幅提升 2~3 倍速度，若需要精準人名可改回預設
    words = pseg.lcut(text, HMM=False)
    
    valid_words = []
    for w in words:
        word = w.word.strip()
        flag = w.flag
        if not word:
            continue
        if flag in STOP_POS or flag[0] in STOP_POS:
            continue
        valid_words.append(word)
        
    return " ".join(valid_words)


def main():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到檔案: {INPUT_FILE}")
        return

    print(f"正在讀取 {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    total_rows = len(df)
    print(f"共 {total_rows:,} 筆資料，準備進行多核心加速斷詞...")

    start_time = time.time()
    num_cores = max(1, cpu_count() - 1)  # 保留 1 顆核心給系統運作
    print(f"🚀 啟動 {num_cores} 核心平行處理...")

    # 使用多行程 Pool 進行加速
    with Pool(processes=num_cores, initializer=init_worker) as pool:
        # chunksize=1000 可以大幅降低行程間傳遞資料的負擔
        results = pool.map(tokenize_text, df["title"].tolist(), chunksize=1000)

    df["tokens"] = results
    elapsed = time.time() - start_time
    print(f"⚡ 斷詞完成！耗時: {elapsed:.2f} 秒 (速度: {total_rows/elapsed:.1f} 篇/秒)")

    # 儲存完整資料
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"✅ 完整斷詞資料已儲存至: {OUTPUT_FILE} (共 {len(df)} 筆)")

    # 儲存 1000 筆 Sample
    df.head(1000).to_csv(SAMPLE_FILE, index=False, encoding="utf-8-sig")
    print(f"✅ 1000 筆斷詞範例已儲存至: {SAMPLE_FILE}")


if __name__ == "__main__":
    main()

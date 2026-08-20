import os
import re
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

# 停用詞性 (p:介詞, c:連詞, u:助詞, e:嘆詞, w:標點, y:語氣詞, o:擬聲詞)
STOP_POS = {"p", "c", "u", "e", "w", "y", "o"}


def init_worker():
    """每個子行程啟動時載入繁體字典與自訂詞庫"""
    jieba.set_dictionary("dict.txt")
    if os.path.exists("user_dict.txt"):
        jieba.load_userdict("user_dict.txt")


def tokenize_text(text):
    """單句斷詞、詞性過濾與標點符號清除"""
    if not isinstance(text, str):
        return ""
    
    words = pseg.lcut(text, HMM=False)
    
    valid_words = []
    for w in words:
        word = w.word.strip()
        flag = w.flag
        
        if not word:
            continue
        
        # 1. 過濾停用詞性
        if flag in STOP_POS or flag[0] in STOP_POS:
            continue
            
        # 2. 正則過濾：刪除純標點符號與特殊符號 (如 / ! ！ % ％ 《 》 ｢ ｣ 等)
        # 只保留含有「中文、英文字母、數字」的詞彙
        if re.match(r"^[^\u4e00-\u9fa5a-zA-Z0-9]+$", word):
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

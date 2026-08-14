import jieba
import pandas as pd

INPUT_FILE = "data/ptt_data_cleaned.csv"
OUTPUT_FILE = "data/ptt_data_tokenized.csv"
SAMPLE_FILE = "data/ptt_data_tokenized_sample.csv"

jieba.set_dictionary("dict.txt")


def tokenize_text(text):
    if not isinstance(text, str):
        return ""
    words = jieba.lcut(text)
    return " ".join([w.strip() for w in words if w.strip()])


def main():
    print(f"正在讀取 {INPUT_FILE} 並進行斷詞...")
    df = pd.read_csv(INPUT_FILE)

    df["tokens"] = df["title"].apply(tokenize_text)

    # 儲存完整斷詞資料（本機訓練用）
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"✅ 完整斷詞資料已儲存至: {OUTPUT_FILE} (共 {len(df)} 筆)")

    # 儲存前 1000 筆 Sample（上傳 GitHub 用）
    df.head(1000).to_csv(SAMPLE_FILE, index=False, encoding="utf-8-sig")
    print(f"✅ 1000 筆斷詞範例已儲存至: {SAMPLE_FILE}")


if __name__ == "__main__":
    main()

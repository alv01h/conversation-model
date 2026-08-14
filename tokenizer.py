# pyrefly: ignore [missing-import]
import jieba
import pandas as pd

INPUT_FILE = "data/ptt_data_cleaned.csv"
OUTPUT_FILE = "data/ptt_data_tokenized.csv"
SAMPLE_FILE = "data/ptt_data_sample.csv"

jieba.set_dictionary("dict.txt")


def tokenize_text(text):
    if not isinstance(text, str):
        return ""
    words = jieba.lcut(text)
    return " ".join([w.strip() for w in words if w.strip()])


df = pd.read_csv("data/ptt_data_cleaned.csv")

df["tokens"] = df["title"].apply(tokenize_text)

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
df.head(1000).to_csv(SAMPLE_FILE, index=False, encoding="utf-8-sig")

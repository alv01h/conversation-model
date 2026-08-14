import os
import re
import pandas as pd

# 支援讀取 data/ptt_data.csv 或根目錄下的 ptt_data.csv
INPUT_FILE = "data/ptt_data.csv" if os.path.exists("data/ptt_data.csv") else "ptt_data.csv"
OUTPUT_FILE = "data/ptt_data_cleaned.csv"


def clean_title(title):
    # 確保是字串格式
    if not isinstance(title, str):
        return None

    # 刪除公告
    if "[公告]" in title:
        return None

    # 刪除 Re:、Fw: 等前綴詞（不分大小寫）
    title = re.sub(r"^(re|fw):\s*", "", title, flags=re.IGNORECASE)

    # 刪除中括號及其內部文字
    title = re.sub(r"\[[^\]]*\]", "", title)

    cleaned = title.strip()
    if not cleaned:
        return None

    return cleaned


def main():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到原始資料檔案: {INPUT_FILE}")
        print("請先執行 crawl_ptt.py 爬取資料！")
        return

    # 確保輸出資料夾存在
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    print(f"原始資料共有: {len(df)} 筆 (讀取自 {INPUT_FILE})")

    df["title"] = df["title"].apply(clean_title)
    df_cleaned = df.dropna(subset=["title"])

    df_cleaned.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"清洗完成！保留了 {len(df_cleaned)} 筆有效資料")
    print(f"已儲存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
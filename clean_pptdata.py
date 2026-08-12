import pandas as pd
import re

INPUT_FILE = "ptt_data.csv"
OUTPUT_FILE = "ptt_data_cleaned.csv"


def clean_title(title):
    # 確保是字串格式（避免出現空值時報錯）
    if not isinstance(title, str):
        return None

    # 步驟 1: 移除包含 [公告] 的資料（整筆過濾）
    if "[公告]" in title:
        return None

    # 步驟 2: 刪除 Re:、Fw: 等前綴詞（不分大小寫）
    title = re.sub(r"^(re|fw):\s*", "", title, flags=re.IGNORECASE)

    # 步驟 3: 刪除中括號及其內部文字（例如 [新聞]、[情報]）
    title = re.sub(r"\[[^\]]*\]", "", title)

    # 步驟 4: 去除前後多餘空白
    cleaned = title.strip()

    # 步驟 5 (Completeness 完整性檢查): 如果清洗後是空字串，則回傳 None
    if not cleaned:
        return None

    return cleaned


def main():
    # 1. 使用 pandas 讀取 CSV
    df = pd.read_csv(INPUT_FILE)
    print(f"原始資料共有: {len(df)} 筆")

    # 2. 對 title 欄位套用 clean_title 函式進行清洗
    df["title"] = df["title"].apply(clean_title)

    # 3. 移除被標記為 None (缺失值) 的列
    df_cleaned = df.dropna(subset=["title"])

    # 4. 輸出成乾淨的 CSV 檔案 (index=False 不輸出流水號)
    df_cleaned.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"清洗完成！保留了 {len(df_cleaned)} 筆有效資料")
    print(f"已儲存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
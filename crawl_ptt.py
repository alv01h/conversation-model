import csv
import time
import requests
from bs4 import BeautifulSoup

# ==========================================
# 1. 基本設定（想抓的看板與頁數）
# ==========================================
BOARDS = ["Stock", "Baseball", "Lifeismoney"]  # 股市板、棒球板、省錢板
PAGES = 20                                     # 每個看板往前爬取 20 頁
OUTPUT_FILE = "ptt_data.csv"                   # 輸出的 CSV 檔案名稱

# 模擬瀏覽器身分 + 跳過 18 歲年齡確認
HEADERS = {"User-Agent": "Mozilla/5.0"}
COOKIES = {"over18": "1"}


# ==========================================
# 2. 爬蟲功能函式
# ==========================================
def get_latest_page(board):
    """取得該看板最新一頁的頁碼"""
    url = f"https://www.ptt.cc/bbs/{board}/index.html"
    res = requests.get(url, headers=HEADERS, cookies=COOKIES)
    soup = BeautifulSoup(res.text, "html.parser")

    # 找到「上頁」按鈕（它的連結通常長這樣：/bbs/Stock/index10308.html）
    prev_link = soup.find("a", string=lambda text: text and "上頁" in text)["href"]
    # 提取其中的數字並 + 1，就是最新頁碼
    prev_page = int(prev_link.split("index")[1].split(".html")[0])
    return prev_page + 1


def crawl_board(board, pages=20):
    """爬取單一看板的標題"""
    latest_page = get_latest_page(board)
    print(f"[{board}] 最新頁碼: {latest_page}，開始往前抓取 {pages} 頁...")

    data = []
    for i in range(pages):
        page_num = latest_page - i
        url = f"https://www.ptt.cc/bbs/{board}/index{page_num}.html"

        res = requests.get(url, headers=HEADERS, cookies=COOKIES)
        soup = BeautifulSoup(res.text, "html.parser")

        # 抓取該頁所有文章的標題
        for item in soup.select("div.r-ent"):
            title_tag = item.select_one("div.title a")
            if title_tag:
                title = title_tag.text.strip()
                # 排除已被作者或板主刪除的文章
                if not title.startswith("(本文已被刪除)"):
                    data.append({"label": board, "title": title})

        time.sleep(0.1)  # 每次請求停頓 0.1 秒，禮貌爬蟲

    print(f"[{board}] 抓取完成，共取得 {len(data)} 筆標題\n")
    return data


# ==========================================
# 3. 主程式流程（執行並存檔）
# ==========================================
def main():
    all_data = []
    print("=== 開始爬取 PTT 看板標題 ===")

    for board in BOARDS:
        board_data = crawl_board(board, pages=PAGES)
        all_data.extend(board_data)

    # 儲存成 CSV 檔案 (utf-8-sig 可避免 Excel 開啟時中文亂碼)
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "title"])
        writer.writeheader()
        writer.writerows(all_data)

    print("=== 全部完成！ ===")
    print(f"總共收集: {len(all_data)} 筆資料")
    print(f"已儲存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

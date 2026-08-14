import csv
import time
import requests
from bs4 import BeautifulSoup

import os

# 股票板 (Stock)、棒球板 (Baseball)、西洽板 (C_Chat)
BOARDS = ["Stock", "Baseball", "C_Chat"]

# 每個看板目標收集筆數（20 萬筆）
TARGET_ARTICLES_PER_BOARD = 200000

# 輸出檔案名稱（統一存放在 data 資料夾）
OUTPUT_FILE = "data/ptt_data.csv"

# 模擬瀏覽器身分 + 跳過 18 歲年齡確認
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
COOKIES = {"over18": "1"}

# 請求逾時（秒）與禮貌延遲（秒）
REQUEST_TIMEOUT = 5
REQUEST_DELAY = 0.05  # 每次請求停頓 0.05 秒，避免被 PTT 伺服器判定為攻擊


# ==========================================
# 2. 爬蟲核心功能函式
# ==========================================
def get_latest_page(session, board):
    url = f"https://www.ptt.cc/bbs/{board}/index.html"
    for retry in range(2):
        try:
            res = session.get(url, headers=HEADERS, cookies=COOKIES, timeout=REQUEST_TIMEOUT)
            if res.status_code == 200:
                soup = BeautifulSoup(res.text, "html.parser")
                prev_link = soup.find("a", string=lambda text: text and "上頁" in text)["href"]
                prev_page = int(prev_link.split("index")[1].split(".html")[0])
                return prev_page + 1
        except Exception as e:
            print(f"[{board}] 取得最新頁碼重試中 ({retry + 1}/3)... 錯誤: {e}")
            time.sleep(1)
    return None


def crawl_board(session, board, writer, csv_file, target_count=200000):
    """
    爬取單一看板直到達到目標筆數或抓到第 1 頁
    - 即時寫入 CSV 檔案（即使中斷資料也不會遺失）
    - 連線異常自動跳過並繼續
    """
    latest_page = get_latest_page(session, board)
    if not latest_page:
        print(f"❌ [{board}] 無法取得最新頁碼，跳過\n")
        return 0

    print(f"🚀 [{board}] 最新為第 {latest_page} 頁，目標抓取: {target_count:,} 筆...")

    board_collected = 0
    current_page = latest_page
    start_time = time.time()

    while current_page >= 1 and board_collected < target_count:
        url = f"https://www.ptt.cc/bbs/{board}/index{current_page}.html"

        try:
            res = session.get(url, headers=HEADERS, cookies=COOKIES, timeout=REQUEST_TIMEOUT)
            if res.status_code == 200:
                soup = BeautifulSoup(res.text, "html.parser")
                page_rows = []

                # 抓取標題
                for item in soup.select("div.r-ent"):
                    title_tag = item.select_one("div.title a")
                    if title_tag:
                        title = title_tag.text.strip()

                        if title and not title.startswith("(本文已被刪除)"):
                            page_rows.append({"label": board, "title": title})

                if page_rows:
                    #寫入 CSV 
                    writer.writerows(page_rows)
                    board_collected += len(page_rows)

        except Exception:
            pass

        # 每 50 頁回報進度，刷入磁碟 (flush)
        if (latest_page - current_page + 1) % 50 == 0 or board_collected >= target_count:
            csv_file.flush()
            elapsed = time.time() - start_time
            speed = board_collected / elapsed if elapsed > 0 else 0
            progress = (board_collected / target_count) * 100
            print(
                f"  [{board}] 頁碼: {current_page:<6} | "
                f"已收集: {board_collected:>7,}/{target_count:,} 篇 ({progress:5.1f}%) | "
                f"速度: {speed:5.1f} 篇/秒"
            )

        current_page -= 1
        time.sleep(REQUEST_DELAY)

    # 確保資料寫入
    csv_file.flush()
    print(f"✅ [{board}] 抓取完成，共取得 {board_collected:,} 筆標題\n")
    return board_collected


# ==========================================
# 3. 主程式流程
# ==========================================
def main():
    print("==========================================")
    print("        PTT 大規模資料爬蟲啟動")
    print(f"目標看板: {', '.join(BOARDS)}")
    print(f"每板目標: {TARGET_ARTICLES_PER_BOARD:,} 筆")
    print(f"輸出檔案: {OUTPUT_FILE}")
    print("==========================================\n")

    total_start = time.time()
    total_collected = 0

    with requests.Session() as session:
        # 開 CSV 
        with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["label", "title"])
            writer.writeheader()

            for board in BOARDS:
                count = crawl_board(
                    session=session,
                    board=board,
                    writer=writer,
                    csv_file=csv_file,
                    target_count=TARGET_ARTICLES_PER_BOARD,
                )
                total_collected += count

    total_elapsed = time.time() - total_start
    hours = int(total_elapsed // 3600)
    minutes = int((total_elapsed % 3600) // 60)
    seconds = int(total_elapsed % 60)

    print("完成")
    print(f"總共收集: {total_collected:,} 筆資料")
    print(f"總耗時: {hours} 小時 {minutes} 分 {seconds} 秒")
    print(f"檔案儲存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

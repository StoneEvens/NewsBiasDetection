---
date: 2026-12-01
member: 士瑋
ai: Claude Code (Opus)
step: s1
status: 完成
branch: s5/士瑋-deliver
commit: 未 commit
decisions: [D-018_s2-time-split-corpus.md]
---

# 用蒐集工具收 2021-01 到 2026-11 的 dataset：188,340 篇（7 家，不含 UDN），以及兩台機器的環境

補記 2026-11-18 到 23 的蒐集過程（S2 v2、S3、S4、S5 都建立在這份資料上），以及跑實驗的機器環境。

## 這次做了什麼

- 依 `tools/news_collection/README.md` 建環境（uv，`requirements.txt`），離線測試 41 passed，跑 smoke test（pts、cna 每天 2 篇）與完整 pilot（8 家，2026-11-11..17，每家每天 15 篇，840 篇全部達標）。
- dataset mode：`python collect.py --contact example@gmail.com --db news.sqlite --month 2021-01..2026-11 --outlets ltn,setn,ctinews,cna,pts,ettoday,tvbs`，每家每週 100 篇，2026-11-18 12:12 到 11-23 01:07（中間兩次中斷後續跑，見「踩過的坑」）。
- 2021-01 單月試跑後拿掉 UDN（見「決定與理由」）。
- 台語文判斷的修正見 `2026-11-25_s1_士瑋_taigi-fix.md`；修正後重跑會自動補抽。

## 結果與數字

- `news.sqlite`（約 1.0 GB，在士瑋的機器 `~/proj/NewsBiasDetection-main/`，不在 repo），489,694 個 HTTP 請求。
- 2021-01-01 到 2026-11-22 共 188,340 篇：ltn、setn、cna、tvbs 各 30,672；ettoday 30,614；pts 30,447；ctinews 4,591（2026 年才有）；udn 0。
- 未達標：ettoday 2021-12 384/442（範圍結尾估得太早，最後一週 13/71）；pts 2024-10 244/443（找到的 ID 範圍 716008..778648 約為正常月份的 13 倍）、2024-12 442/443、2025-02 379/400、2025-10 438/442。合計少 283 篇（0.15%），評估後不補，記錄在這裡。
- 2026-11 只收到 11/22，不是完整月份，S2 不納入。
- 抽取品質（`dataset_report.md`）：發布時間幾乎都來自 JSON-LD；網站錯誤 tvbs 836 次、ettoday 2 次，其餘 0；非中文頁面略過 pts 10,896、ltn 663。
- 每月約 1.5 到 2 小時；瓶頸是每個網站每 2 到 2.5 秒一個請求（`--delay` 2.0 加 0 到 0.5 秒），以及 PTS、TVBS、LTN 的命中率（29% 到 42%）。

## 決定與理由

- 拿掉 UDN：2021-01 試跑時，網址格式 `udn.com/news/story/7314/{id}` 在約 2022-08 以前幾乎全回 404（找到最早的一般新聞約 2023-02），蒐集工具的二分搜尋在空白區段來回、白費請求。改從 2022-09 開始也不行（2022-09 到 11 仍大多查不到）。
- 保留 CTi News：2026 年以前沒有 sitemap，那些月份是 0 篇；2026 年照常收。
- 起點 2021-01：使用者決定；UDN 以外的 6 家 2021 年都收得到。
- `--contact example@gmail.com`：使用者指定，不用真實信箱。

## 細節

- 機器（兩台共用同一個 NFS `/home`；tmux 與程序各自獨立，只能透過 NFS 上的 log 看另一台的進度）：
  - neveroom：2 張 RTX 4090；`/home` 在 NFS，隨機讀取很慢（SQLite 全表掃描、`integrity_check` 可達十幾分鐘），根目錄只剩約 3 GB。
  - coffee：2 張 RTX 4090，GPU0 常被其他使用者佔用，用 GPU1；根目錄只剩約 1 到 3 GB。
- vLLM 0.32 借用 `/home/PTS_project/eval/.venv`（未修改）。HuggingFace 快取在 NFS 上會對唯讀 blob 報 PermissionError：模型改放一般資料夾（`hf download --local-dir`，或連結到快取的實體檔），以 `HF_HUB_OFFLINE=1` 載入。
- 爬蟲執行中不能直接查 `news.sqlite`：讀取會持有鎖，NFS 上鎖很慢，爬蟲寫入等超過 5 秒就 `database is locked` 中斷。要查資料時，先 `kill -STOP` 暫停爬蟲（約 7 秒）、複製到本機、`kill -CONT`，再查副本。直接 `cp` 正在寫入的資料庫，副本必定損壞（檔頭頁數與檔案大小不符）。

## 踩過的坑

- 11/18 13:29 對 `news.sqlite` 做統計查詢，爬蟲寫入逾時中斷，停了約 2 小時；重跑同一個指令後從斷點續跑。
- 台語文規則修正時停掉爬蟲、修正後重跑，2021-01、02 的公視台語新聞自動補抽。
- PTS 2024-10 的 ID 範圍異常未查明原因（可能是一篇發布日期異常的文章帶偏了二分搜尋）。

## 交接

- 下一步：無（資料已交給 S2）。要補 2026-11 時，月底後重跑同一個指令並把 2026-11 加進 S2 的範圍。
- 交給誰／等誰：棨翔（蒐集工具）可參考 UDN 與 PTS 2024-10 的情況。
- 需要誰先交什麼：無。

## 對規範文件的影響

- 《協作規範》第 2 節 S1：資料改為 dataset 2021-01..2026-11（`news.sqlite`），不含 UDN；S2 使用 2021-01..2026-10（D-018）。

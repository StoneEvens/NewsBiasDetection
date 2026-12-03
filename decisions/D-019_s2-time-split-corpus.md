---
id: D-019
title: S2 改用 2021-01 到 2026-10 的語料、以行為單位的清理、近似重複的 dup_group，以及依時間切 70/20/10
status: 已定案
date: 2026-11-25
decided_by: 士瑋（S2 負責人）；切分比例 70/20/10 已在組會確認
steps: [s1, s2, s3, s4, s6, s7]
---

# D-019 S2 改用 2021-01 到 2026-10 的語料、以行為單位的清理、近似重複的 dup_group，以及依時間切 70/20/10

取代 D-016。

## 背景

- D-016 的暫定規則是隨機分層切分 70/15/15，dup_group 只抓全文完全相同的文章，語料是 S1 的 12,544 篇（2026-01 到 10 月）。
- S2 負責人用蒐集工具收了 2021-01 到 2026-11 的資料（dataset mode，每家每週 100 篇），想用較長的時間範圍，並讓 test 是模型沒看過的未來月份。
- 隨機切分會讓同一事件的報導同時出現在 train 與 test，高估模型表現；只抓完全相同的全文，抓不到通稿轉載時改了幾個字的情況。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 隨機分層 70/15/15（D-016） | 各 split 的媒體與月份分布相同 | 同一事件跨 split；test 不代表未來 |
| 依時間切 70/15/15 | 不必改契約 | valid 較小 |
| 依時間切 70/20/10（選這個） | test 全是較晚的月份；valid 夠大可調參數 | 要改契約的 `split_ratio`；test 與 train 的主題分布不同（例如 2026 選舉） |

## 決定

1. 語料：蒐集工具 2021-01 到 2026-10 的 dataset（S1 以 `load.months: "2021-01..2026-10"`、`per_month: null` 載入，共 186,639 篇）。不含 UDN（網站上已找不到約 2022-08 以前的文章，`preprocess.exclude_outlets`）。CTi News 只有 2026 年的資料（sitemap 從 2026-01 開始）。2026-11 只收到 11/22，不是完整月份，不納入。
2. 清理：`steps/s2_preprocess/lines.py`，以行為單位。同一媒體在至少 10 篇出現、長度 150 字以內的行視為模板；另以規則刪除重複的標題、署名與電頭、圖說、編輯署名、宣導專線、社群嵌入署名與文末的延伸閱讀。不替換媒體名稱，不做 NFKC。原型 `clean.py` 保留給 S4 處理 Cook 的文章。
3. 斷詞：沿用原型 `segment.py`（CKIP bert-base），只斷清理後的全文（`preprocess.include_title: false`）。
4. `n_chars`：清理後全文去掉空白後的字數（標點照算）。
5. `dup_group`：`steps/s2_preprocess/dedup.py`。清理後全文去空白後的字元 5-gram，Jaccard >= 0.8，且發布相隔 <= 3 天，連通的文章同一組。
6. `split`：依發布月份切，train、valid、test 依時間先後，切點在完整月份的邊界：valid 從 2025-03 開始，test 從 2026-05 開始（`preprocess.split_cuts`，由累計比例最接近 70/20/10 的月份邊界算出後固定）。同一個 dup_group 放進組內最早一篇所在的 split。
7. 契約：`common/contracts.py` 的 `split_ratio` 目標改為 (0.70, 0.20, 0.10)，容許誤差不變（±0.02）。

## 影響

- 程式：`steps/s2_preprocess/lines.py`、`dedup.py`（新增），`deliver.py`（切分與 dup_group 改寫），`segment.py`（空白全文不送 CKIP），`__init__.py`（`run_clean` 改指向 `lines.py`，公開函式簽名不變），`config.yaml` 的 `preprocess`、`cleaning`，`common/contracts.py` 的 `split_ratio`，`requirements.txt` 加 `datasketch`。
- 下游步驟：
  - S1（棨翔）：S2 的語料改由 dataset 的 2021-01 到 2026-10 全部文章組成，不再是每月 1,000 篇的取樣；`config.yaml` 的 `load` 段落沒有改，由 S1 決定是否改預設值。
  - S3（士瑋）：`s3_topics` 要與 `s2_articles_v2` 一一對應。
  - S4、S6、S7：split 改為依時間；valid 與 test 的期間見上。原型用 S1 的 12,544 篇，`article_id` 只在 2026-01 到 10 月的文章重疊。
- 文件：協作規範第 3 節 s2_articles 的 split 規則（70/15/15 → 依時間 70/20/10）、dup_group 定義、n_chars 定義、資料範圍，待更新（由彥勳寫回）。

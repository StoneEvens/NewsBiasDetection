---
date: 2026-11-25
member: 士瑋
ai: Claude Code (Opus)
step: s2
status: 完成
branch: s2/士瑋-time-split
commit: 未 commit
decisions: [D-018_s2-time-split-corpus.md, D-016_split-rule-handoff.md]
---

# S2 交付 s2_articles_v2：2021-01 到 2026-10 共 186,327 篇，以行清理、近似重複 dup_group、依時間切 70/20/10

## 這次做了什麼

- 用蒐集工具收 2021-01 到 2026-11 的 dataset（每家每週 100 篇），S1 以本機設定載入 2021-01 到 2026-10 全部文章。
- 清理改寫成以行為單位（`steps/s2_preprocess/lines.py`），取代原型的清理作為 S2 的 `run_clean`；原型 `clean.py` 保留給 S4。
- 新增 `steps/s2_preprocess/dedup.py`：近似重複的 dup_group。
- `deliver.py` 改成依發布月份切 train、valid、test，同組放同一 split。
- `segment.py`：空白全文不送 CKIP（原本會讓 CKIP 丟 `ValueError: max() arg is an empty sequence`），以及讀 `preprocess.include_title`。
- `common/contracts.py` 的 `split_ratio` 目標改為 70/20/10（組會已確認），`tests/test_contracts.py` 的測試資料跟著改。
- 新增 `tests/test_s2_lines.py`（清理規則、模板行、dup_group、切點、空白全文）。
- D-018 定案，D-016 標為已取代。

## 結果與數字

- S1 載入：186,639 篇（cna 30,429、ctinews 4,348、ettoday 30,371、ltn 30,429、pts 30,204、setn 30,429、tvbs 30,429），2.1 分鐘。
- 清理（0.8 分鐘），字數中位數由清理前到清理後：cna 654→568、ctinews 579→575、ettoday 664→580、ltn 612→513、pts 589→565、setn 659→556、tvbs 629→615。清理後沒有正文：ltn 243、pts 69（抓取時只抓到網頁選單或圖說）。
- 斷詞：186,639 篇全部由快取取得（見「細節」），4.1 分鐘。每篇詞數：cna 287.2、ctinews 310.9、ettoday 321.2、ltn 269.5、pts 297.3、setn 329.4、tvbs 340.8。
- 交付 `output/s2/s2_articles_v2.jsonl`：186,327 篇（排除 312 篇沒有正文），15.6 分鐘（dup_group 佔大部分）。
  - split：train 129,760（69.6%，2021-01..2025-02）、valid 38,188（20.5%，2025-03..2026-04）、test 18,379（9.9%，2026-05..2026-10）。
  - dup_group：631 組、1,265 篇（628 組 2 篇、3 組 3 篇）；472 組跨媒體（多為中央社通稿轉載）。因同組放同一 split 而移動的文章：0 篇。
- 契約檢查：`python -m common.check s2_articles output/s2/s2_articles_v2.jsonl` 全部通過。
- 評估節點：`python -m steps.s7_eval.run E1` 寫入 `output/s7/runs/20261125_1037_E1.csv`：dup_rate 0.0068；n_articles cna 30,429、ctinews 4,348、ettoday 30,371、ltn 30,186、pts 30,135、setn 30,429、tvbs 30,429。E1 尚無門檻，passed 為空。
- 測試：`python -m pytest -q` 181 passed。

## 決定與理由

- 依時間切：test 全是較晚的月份，避免同一事件跨 split；切點固定在 `preprocess.split_cuts: ["2025-03", "2026-05"]`，補抽或重跑時不會移動。比例由「累計篇數最接近 70/20/10 的月份邊界」算出（`deliver.month_cuts`）。
- dup_group 加「發布相隔 <= 3 天」：中央社每天的台股開盤、樂透開獎文字幾乎相同，不加會被串成跨月的大組。
- 同組放組內最早一篇的 split：讓 test 不含 train 看過的重複文章。這次沒有任何組跨切點。
- 清理不替換媒體名稱、不做 NFKC：交付檔的全文保持原樣，供 S3 的語言模型與人工閱讀。原型的 `outletname` 處理只在 S4 用 `clean_articles` 時發生。
- `n_chars` 改為去空白的字數（原型是 `len(text)`），清理後的段落換行不會影響字數。
- 只斷全文、不含標題：`preprocess.include_title: false`。沒改 `segmentation.include_title`，因為 S4 的 `cook.py` 也讀它。
- 沒選：用原型的 `byline_patterns.tsv` 加模板段落規則。它以 12 個中文字的段落比對，對這份語料的模板（多為整行的短句，例如宣導專線、相關新聞時間列）抓得不完整。

## 細節

- 本機設定 `config.local.yaml`（不 commit）：`fetcher.database` 指向士瑋機器上的蒐集資料庫，`load.months: "2021-01..2026-10"`、`per_month: null`、`full_months: []`，`segmentation.device: -1`。指令：
  - `python -m steps.s1_collect.run load --config config.local.yaml`
  - `python -m steps.s2_preprocess.run clean --config config.local.yaml`，之後 `segment`、`deliver` 同樣加 `--config`
- 斷詞快取：同樣的清理規則先在 repo 外跑過一次 CKIP（ckiplab bert-base，`use_delim=True`，batch 128，RTX 4090，約 5.8 小時），再以 `segment.fingerprint("ckip:bert-base", text)` 寫進 `output/s2/segment/cache/segments.jsonl.gz`，所以 repo 內沒有重新跑 CKIP。那次呼叫沒有傳 `max_length`（`segment.py` 傳 509），只影響超過 509 字的句子。
- 蒐集資料：2021-01..2026-11 共 188,340 篇（不含 UDN）。缺漏：ettoday 2021-12 少 58 篇，pts 少 225 篇（主要在 2024-10，找出的 ID 範圍過寬），其他月份都達到每週 100 篇。
- 需要台語文修正（分支 `s1/士瑋-taigi-fix`）才會得到同樣的 186,639 篇：S1 用蒐集工具的 `usable()`。本分支建在那個分支之上。

## 踩過的坑

- `python -m steps.s1_collect.run --config ...` 不指定步驟會出現 `invalid choice: ['all']`；要寫 `run load`。這是 `common/runner.py` 的既有行為，沒有改。
- 空白全文送進 CKIP 會丟例外；已在 `segment_cached` 處理並加測試。
- dup_group 第一版的 union-find 只收集非根節點，兩篇一組時只有一篇拿到組名；測試抓到後改成收集全部文章。
- dup_group 的 MinHash 是純 Python 單核心，18.6 萬篇約 15 分鐘、記憶體約 17GB。要更快可改用 `MinHash.bulk`。

## 交接

- 下一步：S3 用 `s2_articles_v2` 產生 `s3_topics`（士瑋）；gpt-oss-20b 與 gemma-4-31B-it 的 CAP 主要議題分類已在 repo 外跑完，待依 D-017 定契約欄位後整理進 S3。
- 交給誰／等誰：
  - 棨翔（S1）：S2 的語料改為 dataset 的 2021-01 到 2026-10 全部文章，請決定 `config.yaml` 的 `load` 預設值是否跟著改；蒐集工具的台語文修正在 PR `s1/士瑋-taigi-fix`。
  - 棨翔（S6）、襄茗（S4）、建幃（S7）：split 改為依時間，期間見上；原型的 12,544 篇只與 2026-01..10 重疊。
  - 彥勳：協作規範第 3 節要寫回 D-018。
- 需要誰先交什麼：無。

## 對規範文件的影響

- 《協作規範》第 3 節 s2_articles：
  - split：由「70/15/15，以 dup_group 為單位」改為「依發布月份切，train 2021-01..2025-02、valid 2025-03..2026-04、test 2026-05..2026-10，約 70/20/10；同一 dup_group 放組內最早一篇的 split」。
  - dup_group：由「全文完全相同」改為「清理後全文字元 5-gram Jaccard >= 0.8 且發布相隔 <= 3 天」。
  - n_chars：清理後全文去空白的字數。
  - 資料範圍：2021-01 到 2026-10，7 家（不含 UDN），186,327 篇。
- 《研究方法定稿》第 2 節：語料期間與 UDN 不納入的原因。

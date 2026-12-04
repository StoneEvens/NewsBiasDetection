# S2 前處理與切分

| 項目 | 內容 |
|---|---|
| 負責人 | 士瑋 |
| 期限 | 11/20 |
| 輸入 | S1 的樣本 `output/<dataset>/s1/articles.jsonl.gz`；v2 用 dataset 的 2021-01 到 2026-10 全部文章（186,639 篇，`load.months: "2021-01..2026-10"`、`per_month: null`，D-019） |
| 輸出 | `s2_articles_v<版本>.jsonl` |
| 公開介面 | `load_articles()` |
| 評估節點 | E1 |
| 怎麼跑 | `python -m steps.s2_preprocess.run`（清理、斷詞）；`python -m steps.s2_preprocess.run deliver`（交付檔） |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 2 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s2` 的紀錄。

article_id 由這一步產生：媒體代碼_網址 SHA-1 前 10 碼。之後所有步驟都靠它對回文章，不得另編。

規則見 D-019（取代 D-016）：

| 部分 | 檔案 | 規則 |
|---|---|---|
| 清理 | `lines.py` | 以行為單位：同一媒體至少 10 篇出現、150 字以內的行視為模板；規則刪除重複標題、署名與電頭、圖說、編輯署名、宣導專線、社群嵌入署名、文末延伸閱讀。不替換媒體名稱 |
| 斷詞 | `segment.py` | CKIP bert-base，只斷清理後全文（`preprocess.include_title: false`）；空白全文不送 CKIP |
| dup_group | `dedup.py` | 字元 5-gram Jaccard >= 0.8 且發布相隔 <= 3 天者同組 |
| split | `deliver.py` | 依發布月份，train 2021-01..2025-02、valid 2025-03..2026-04、test 2026-05..2026-10（`preprocess.split_cuts`），約 70/20/10；同組放組內最早一篇的 split |

`n_chars` 是清理後全文去空白的字數。清理後沒有正文的文章（v2 為 312 篇，抓取失敗）不放進交付檔。

原型（棨翔）的 `clean.py` 與 `resources/cleaning/` 仍是公開介面，S4 用來處理 Cook 的文章；媒體對照在 `resources/outlets.tsv`。

cook 資料集（Plan D，`--dataset cook`）：清理用原型的 `clean.py` 加上 Cook 媒體的名單（`cook_clean.py`；以行清理需要同一媒體 10 篇以上）；斷詞同樣不含標題；split 沿用 Cook et al. 的切分（`split_method: given`，dev 改稱 valid）；媒體對照 `resources/outlets_cook.tsv`。契約的媒體與 70/20/10 比例檢查只適用於 news。

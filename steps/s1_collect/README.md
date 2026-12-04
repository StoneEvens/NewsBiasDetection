# S1 取樣

| 項目 | 內容 |
|---|---|
| 負責人 | 棨翔 |
| 期限 | 已完成 |
| 輸入 | news：蒐集工具的資料庫，本機副本 `data/news_collection/news.sqlite`（唯讀；`data/` 不進版控）；cook：`data/cook_collection/` 與 Cook 資料集檔（`config.yaml` 的 cook 段，Plan D） |
| 輸出 | `output/<dataset>/s1/articles.jsonl.gz`（doc_id = 網址、outlet、month、pub_day、section、title、text）、`articles_meta.csv`、`summary.csv` |
| 公開介面 | `load_dataset(cfg)` |
| 評估節點 | 無（E1 在 S2） |
| 怎麼跑 | `python -m steps.s1_collect.run [--dataset cook]`（或 `python run.py load`） |

規格以協作規範第 3 節與 `common/contracts.py` 為準。目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s1` 的紀錄。

設定：`config.yaml` 的 `fetcher` 與 `load`（`per_month`、`full_months`、`seed`）。可用與否直接用蒐集程式的 `usable()`，兩邊不會不一致（D-004）。

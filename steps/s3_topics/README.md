# S3 主題分類

| 項目 | 內容 |
|---|---|
| 負責人 | 士瑋 |
| 期限 | 11/22 |
| 輸入 | s2_articles 的 article_id、title、text |
| 輸出 | `s3_topics_v<版本>.jsonl` |
| 公開介面 | `load_topics()`、`in_scope_ids()` |
| 評估節點 | E2 |
| 怎麼跑 | `python -m steps.s3_topics.run [--limit N]`（需要 LM Studio） |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 3 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s3` 的紀錄。

原型（棨翔）：全部主題（D-007），主題清單在 `resources/topics/topics.tsv`。輸出 `output/s3/topics.csv` 與契約欄位不同（D-017）。公開介面另有給 S4 用的 `LMStudio`、`label_all`。

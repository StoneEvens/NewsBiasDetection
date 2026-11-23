# S2 前處理與切分

| 項目 | 內容 |
|---|---|
| 負責人 | 士瑋 |
| 期限 | 11/20 |
| 輸入 | S1 的樣本 `output/s1/articles.jsonl.gz`（目前 12,544 篇）；蒐集工具匯出的全部 34,744 篇在 `data/news_collection/exports/dataset_sample.jsonl` |
| 輸出 | `s2_articles_v<版本>.jsonl` |
| 公開介面 | `load_articles()` |
| 評估節點 | E1 |
| 怎麼跑 | `python -m steps.s2_preprocess.run`（清理、斷詞）；`python -m steps.s2_preprocess.run deliver`（交付檔） |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 2 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s2` 的紀錄。

article_id 由這一步產生：媒體代碼_網址 SHA-1 前 10 碼。之後所有步驟都靠它對回文章，不得另編。

原型（棨翔）：清理名單在 `resources/cleaning/`，媒體對照在 `resources/outlets.tsv`。交付檔的 split 是暫定規則（D-016）。公開介面另有給 S4 用的清理與斷詞函式。

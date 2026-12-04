# S3 主題分類

| 項目 | 內容 |
|---|---|
| 負責人 | 士瑋 |
| 期限 | 11/22 |
| 輸入 | s2_articles 的 article_id、title、text |
| 輸出 | `s3_topics_v<版本>.jsonl` |
| 公開介面 | `load_topics()`、`in_scope_ids()` |
| 評估節點 | E2 |
| 怎麼跑 | `python -m steps.s3_topics.run cap`（兩個模型，需要 vLLM）；`python -m steps.s3_topics.run deliver`（交付檔與 `topics.csv`） |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 3 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s3` 的紀錄。

現行做法（D-020）：CAP 主要議題（`resources/cap/categories.json`，codebook 頁面列出的 20 個主要議題加上另加的 0「無政策議題／其他」），每篇由兩個模型各標一次：

| 欄位 | 內容 |
|---|---|
| `cap_code_<模型鍵>` | `cap.models` 兩個模型各自的代碼，無效為 null；鍵依 config（D-024）。`config.yaml`：`cap_code_gptoss`（openai/gpt-oss-20b，`reasoning_effort: low`）、`cap_code_gemma`（google/gemma-4-31B-it，QAT w4a16，thinking 關閉）；`config.prototype.yaml`：`cap_code_qwen`、`cap_code_gemma`（LM Studio） |
| `cap_code`、`cap_label` | 兩者一致時的代碼與中文名稱，否則 null |
| `agree` | 兩者一致 |
| `in_scope` | 一律 true（全部主題，D-007） |
| `analysis_value` | null（暫不使用） |

模型由 vLLM（OpenAI 相容 API）或 LM Studio（`backend: lmstudio`，D-027）提供，見 `cap.models`；讀兩個模型的欄位用 `common.models.topic_codes`。答案存在 `output/<dataset>/s3/cap/labels_<key>.jsonl`，重跑只問還沒有答案的文章。`deliver` 另寫 `output/<dataset>/s3/topics.csv`（原型格式，`group` = `cap_label`）給 S4 分組。

原型（棨翔）：每篇一個自訂主題，`resources/topics/topics.tsv`、`topics.py`（`run topics`，需要 LM Studio）。公開介面另有給 S4 用的 `LMStudio`、`label_all`。

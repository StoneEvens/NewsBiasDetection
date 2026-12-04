# S4 框架標注

| 項目 | 內容 |
|---|---|
| 負責人 | 襄茗（S4a 從 prompt、中文 codebook 到執行，沿用士瑋 S3 的雙模型流程；S4b gold set 統籌與裁決） |
| 期限 | prompt、codebook 與兩模型合併規則 11/21；v0（train 全部 in_scope）11/25；v1（補上 valid、test，同一個 prompt）11/28；S4b 11/29 |
| 輸入 | s2_articles、in_scope 文章（S3） |
| 輸出 | `s4_frames_llm_v<版本>.jsonl`、`s4_gold_v<版本>.jsonl` |
| 公開介面 | `load_frames_llm()`、`load_gold()` |
| 評估節點 | E3（gold set 定案前先全組試標 10 篇，量每篇時間） |
| 怎麼跑 | `python -m steps.s4_frames.run llm_labels deliver [--dataset cook]`（需先跑 S3；模型在 LM Studio 或 vLLM）；cut-off：`python tools/cutoffs/fit_cutoffs.py`（cook 的 labels.csv，模型或 codebook 改了才跑） |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 4 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s4` 的紀錄。

codebook 在 `resources/frames/`，Cook 資料集在 `resources/framing/`，cut-off 在 `resources/cutoffs/`（`cutoffs_<鍵1>_<鍵2>.csv`，tools/cutoffs 擬合）。每個資料集各跑一次（Plan D）：`output/news/s4/`、`output/cook/s4/`；cook 另寫 `s4_gold`（Cook 的兩位標注者，可超過 3 個框架）。投票模型就是 S3 的 `cap.models`（D-024）。公開介面另有 `run_llm_labels`、`coder_labels`，以及給 tools/cutoffs 的 `load_definitions`、`settings`、`source_name`。

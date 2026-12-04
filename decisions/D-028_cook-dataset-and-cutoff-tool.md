---
id: D-028
title: Cook et al. 的資料改為自己的資料集（--dataset cook），cut-off 由工具擬合
status: 已定案
date: 2026-12-04
decided_by: 棨翔（S1、S5、S6 負責人；S2–S5 交接後）
steps: [s1, s2, s3, s4, s5, s6, s7]
---

# D-028 Cook et al. 的資料改為自己的資料集（--dataset cook），cut-off 由工具擬合

## 背景

我們的流程跑不起來沒有 Cook：S4 `llm_labels` 在同一次執行裡問 Cook 的文章並擬合 cut-off，S4 `cook` 在 S4 裡另外做 Cook 的清理、斷詞與計分，S5、S6 直接讀 Cook 的檔，Cook 的主題還是原型的 20 類。Cook 的文章其實要走跟我們一樣的步驟。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 維持現狀（Cook 在 S4 裡） | 不用改 | news 的流程依賴 Cook；Cook 沒有 CAP 主題，設計 C 的 topic-only 無法解讀 |
| 另寫一條 Cook 專用流程 | 兩邊分開 | 程式重複，兩邊會漸漸不一致 |
| 同一條流程加資料集開關 | 每一步的程式與契約檔都共用 | 輸出路徑多一層，要遷移一次 |

## 決定

1. `--dataset news|cook`（`python run.py`、每一步的 `run.py`）；預設 news。結果放在 `output/<資料集>/<步驟>/`（`NBD_DATA/<資料集>/`）；`load_*` 可指定 `dataset`。`config.yaml` 的各段是 news 的設定，`datasets: cook:` 只列不同處。
2. Cook 走 S1 到 S6：S1 讀 `data/cook_collection/` 與 Cook 資料集檔（274 篇）；S2 用原型的清理加 Cook 媒體名單（以行清理需要同一媒體 10 篇以上），斷詞不含標題（與 news 相同，D-019），split 沿用 Cook 的 train、dev（改稱 valid）、test；S3 用同樣的 CAP 與兩個模型；S4 寫 `s4_frames_llm`（模型投票，給基準比較與 cut-off 工具）與 `s4_gold`（兩位標注者與最終標籤）；S5 不嵌入，用 news 的詞彙、詞分數與語料平均計分；S6 跑設計 A。S4 `cook` 刪除。
3. 契約：媒體、70/20/10 比例與每篇至多 3 個框架的檢查只適用於 news；Cook 的標注者可標超過 3 個框架。
4. cut-off 是工具建的資源：`tools/cutoffs/fit_cutoffs.py` 讀 cook 的 `labels.csv` 與 Cook 的最終標籤，在 train + dev 上擬合（share 或 F1），寫 `steps/s4_frames/resources/cutoffs/cutoffs_<鍵1>_<鍵2>.csv`（進版控）。S4 只讀檔，模型、框架或方法不符就拒絕。
5. S6 依資料集：news 跑設計 B、`ours` 模型、我們文章的樣貌（只算 d 與主題內 d，不做 bootstrap 與置換檢定，10,000 篇以上太慢）；cook 跑設計 A、與兩位標注者比較、學習曲線、`cook_coders` 模型、Cook 文章的完整樣貌與人工檢查表；`compare`（兩個都跑完後）做設計 C、halves 比較與各資料集的 d，寫在 `output/news/s6/compare/`。
6. 刪掉的檢查表：S4 `cook` 的 coverage、missing_words、axis_shift 沒有搬過來。

## 影響

- 程式：`common/{paths.py, config.py, runner.py, contracts.py, check.py}`、`run.py`、`steps/s1_collect/cook.py`（新）、`steps/s2_preprocess/{cook_clean.py（新）, deliver.py, lines.py, resources/outlets_cook.tsv（新）}`、`steps/s4_frames/{llm_labels.py, deliver.py, run.py}`（`cook.py` 刪除）、`steps/s5_microframe/{embed.py, vocab.py, score.py, __init__.py}`、`steps/s6_frame_model/{frames.py, run.py}`、`tools/cutoffs/`（新）。
- 下游步驟：S7 的節點依 `NBD_DATASET` 讀資料集（測試的路徑改成 `<NBD_DATA>/news/`）。士瑋的全量要放在 `<NBD_DATA>/news/`，並補 gpt-oss + Gemma 的 cut-off 檔（他 12/1 的 `cutoffs.csv`）。
- 文件：協作規範第 1 節的資料位置（`<NBD_DATA>/<資料集>/<步驟>/`）、第 3 節的 s4_gold（Cook 可超過 3 個框架），待更新（由彥勳寫回）。

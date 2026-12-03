---
id: D-024
title: 兩個模型的欄位依 config 的模型鍵命名（取代 D-020、D-022 的 gpt／gemma 固定名稱）
status: 已定案
date: 2026-12-04
decided_by: 棨翔（S2–S5 交接後負責人）；士瑋、建幃同意（2026-12-03）
steps: [s3, s4, s6, s7]
---

# D-024 兩個模型的欄位依 config 的模型鍵命名

## 背景

D-020 的 `s3_topics` 用 `cap_code_gpt`、`cap_code_gemma`，D-022 的 `s4_frames_llm` 的 `votes` 鍵由模型名稱猜（名稱含 gpt -> `gpt`、含 gemma -> `gemma`）。本機用 Qwen + Gemma 跑時，Qwen 的答案會放在 `gpt` 欄，或因為名稱猜不到而變成完整模型名稱，欄位與實際模型不符。換模型的人都會遇到。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 沿用固定名稱，說明檔記錄實際模型 | 不用改程式與既有檔 | 欄名與模型不符；猜名稱的規則換模型就錯 |
| 固定的中性名稱（例如 a、b） | 欄名穩定 | 一樣看不出是哪個模型；既有檔也要改 |
| 模型鍵由 config 宣告，欄名依鍵命名 | 任何模型都對得上；說明檔記錄鍵與完整名稱 | 欄名不固定，讀取要透過共用函式；既有檔要遷移 |

## 決定

1. 兩個模型只在一處宣告：`cap.models`，每個有短鍵（字母、數字、底線），恰好兩個。S4 用同樣的兩個模型投票（D-021），不另列：`llm_labels.models` 不再使用（設定了會報錯並說明改法）；只有 S4 需要的設定依鍵放在 `llm_labels.model_options.<鍵>`（例如 gpt-oss 的 `think: true`），其他試用模型放 `llm_labels.extra_models`（預設不投票）。
2. `s3_topics` 的欄位為 `cap_code_<鍵>`；`s4_frames_llm` 的 `votes` 鍵為同一組鍵。說明檔 `model_keys` 記錄鍵 -> 完整模型名稱。
3. 讀取一律透過 `common/models.py`（`topic_keys`、`topic_codes`、`vote_keys`、`config_keys`），不寫死模型名稱。
4. 契約（`common/contracts.py`）檢查恰好兩個 `cap_code_<鍵>`、每列相同；`votes` 恰好兩個鍵、每列相同、14 個框架各 0–3。
5. 既有交付檔用 `tools/contract_migration/migrate.py model-keys` 遷移（複製到新資料夾，不改原檔）；士瑋 12/1 的檔案：`--s3 gpt=gptoss,gemma=gemma --s4 gpt=gptoss,gemma=gemma`（已在他的 186,327 與 185,252 篇上試過，契約通過）。

## 影響

- 程式：`common/models.py`（新增）、`common/contracts.py`、`steps/s3_topics/{cap.py, deliver.py}`、`steps/s4_frames/{llm_labels.py, deliver.py}`（`voting_models` 由 `cap.models` 取模型）、`steps/s7_eval/{e2_checks.py, nodes.py}`、`config.yaml`（`cap.deliver` 的 gpt／gemma 對應移除；`llm_labels.models` 改為 `model_options`、`extra_models`）。
- 快取：答案的快取鍵仍是「模型名稱｜thinking 設定｜note」，與 `llm_labels.models` 時相同，所以士瑋與本機已問過的答案都沿用（本機 21,938 個答案全數命中，S4 交付檔重建後逐列相同）。
- 下游步驟：S6 讀 `topic_codes`；S7 E2 讀 `topic_codes`。士瑋不再需要另外的 `config.s4_gptoss.yaml` 列模型：`config.yaml` 的 `cap.models`（gpt-oss-20b、gemma-4-31B-it）就是 S4 的投票模型，gpt-oss 的 `think: true` 已在 `model_options`。
- 文件：協作規範 S3、S4 節的欄位名稱（待更新，由彥勳寫回）。

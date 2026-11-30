---
id: D-020
title: S4 框架標注改用 S3 的兩個模型（gpt-oss-20b、gemma-4-31B-it）投票，並標注 S5 有分數的全部文章
status: 提議
date: 2026-11-28
decided_by: 襄茗（S4 負責人）待確認；士瑋提出並先跑完
steps: [s3, s4, s6]
---

# D-020 S4 框架標注改用 S3 的兩個模型（gpt-oss-20b、gemma-4-31B-it）投票，並標注 S5 有分數的全部文章

## 背景

- S4 原型（11/16）用 LM Studio 的 qwen3.5-9b 與 gemma-4-e4b 兩個模型投票，並只標每月 1,000 篇（`llm_labels.per_month: 1000`），是為了快速實驗。
- S3 已改用 gpt-oss-20b 與 gemma-4-31B-it（D-019）。S4 的框架標注應與主題分類使用同樣的模型。
- 後續實驗需要全部文章的框架標籤，不是抽樣。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 沿用原型兩模型、每月 1,000 篇 | 原型數字可重現 | 模型與 S3 不同；只有約 38% 的 train 有標籤 |
| gpt-oss-20b 單模型、全部文章（先做這個） | 與 S3 同模型；全部 185,257 篇有標籤；約 10 小時 | Cook 上 F1 0.609，低於原型的兩模型投票（約 0.678，算法不完全相同） |
| 再加 gemma-4-31B-it 投票（最後選這個） | 與 S3 完全一致；Cook F1 0.695（test 0.729），高於人工一致性 0.655 | 需要兩張 GPU，gemma 約 33 小時 |

## 決定（提議）

1. 模型：openai/gpt-oss-20b（vLLM，OpenAI API，`think: true`、`reasoning_effort: low`、`think_max_tokens: 4000`）與 google/gemma-4-31B-it（QAT w4a16，`think: false`），與 S3 相同。投票沿用原型：強度相加（`vote: mean`），每個框架的 cut-off 以 share 在 Cook train+dev 上擬合。
2. 範圍：`llm_labels.per_month: all`，標注 S5 有分數的全部文章，不抽樣。
3. 程式（向下相容，沒設定時行為不變）：
   - `steps/s3_topics/topics.py` 的 `LMStudio`：openai API 可選擇送 `reasoning_effort`（vLLM 的 gpt-oss 需要每次請求帶上；伺服器端 `--default-chat-template-kwargs` 實測無效）。
   - `steps/s4_frames/llm_labels.py`：`make_client` 把模型設定的 `reasoning_effort` 傳給客戶端；`per_month` 接受 `all`；模型可各自設 `base_url`（兩個伺服器）；`offline: true` 的模型只用快取的答案（另一個模型佔用 GPU 時不必開它的伺服器）。

## 影響

- 程式：上述兩個檔案；`config.yaml` 的 `llm_labels` 未改（仍是原型的兩模型、每月 1,000 篇），由襄茗決定是否改預設值。
- 下游步驟：S6 可用全部文章的框架標籤（`output/s4/llm_labels/vote_ours.csv`）。
- 文件：方法定稿第 4 節的標注模型與範圍，待更新。

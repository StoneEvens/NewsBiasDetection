---
date: 2026-12-10
member: 棨翔
ai: Claude (Opus)
step: s6
status: 完成
branch: s6/棨翔-predict
commit: 見本分支「[s6] ours_context 分段計算與 predict 省記憶體」
decisions: []
---

# ours_context 改成分段計算、predict 省記憶體，並在全量資料上完成 frames 與 predict

## 這次做了什麼

- `context.py`：一個 batch 依詞數切成幾段（`frames.context.max_batch_tokens`，預設 20000），梯度累加，結果與整批相同，GPU 記憶體有上限；每個 epoch 記錄留下 20% 的 loss 與秒數；`score_articles` 也分段。
- `predict.py`：讀文章時只留切分與 tokens；valid 標籤直接讀 S4，不再載入整個 `load_set`；ours_context 的前 10 個詞改用 numpy `bincount`。
- 新測試 `test_pieces_give_the_batch_gradient_and_scores`：分段的梯度與分數等於整批。
- 在棨翔的電腦（GPU）上用士瑋的全量資料跑 `frames` 與 `predict`。

## 結果與數字

- 全量 train 128,917 篇（留 25,783 篇），詞彙 161,445、修飾詞 325；λ = 0.0001，最佳 epoch 49（共 57）。
- valid 38,024 篇：ours AUC 0.9394、micro-F1 0.742（與伺服器上的 ours 相同，cut-off 一致）；ours_context AUC 0.9458、F1 0.754；差 AUC +0.0064 [+0.0061, +0.0067]、F1 +0.0125 [+0.0112, +0.0136]（成對 bootstrap）。
- 逐框架 F1：14 個裡 13 個上升；公平與平等 +0.048（0.511 到 0.560）、健康與安全 +0.026、文化認同 +0.023、民意 +0.022、經濟 +0.021；只有道德 −0.005。
- 交付：`s6_predictions_v2`、`s6_contributions_v2`（各有說明檔）、`predict/valid_compare.csv`、`predict/valid_report_ours_context.csv`。
- 測試：S6 的 30 個全過（test_context 5 個）。

## 決定與理由

- 分段只改計算方式，不改結果，所以預設值放在 `config.yaml`，GPU 小的人再調低。
- 用單一語言模型的標籤訓練（原型，ours）：gemma 的標籤比投票好學一點（F1 約 +0.02），但與 Cook 人工標注的一致度較低（test F1 0.670，投票 0.714），所以維持投票作為訓練目標。

## 細節

- 指令：`python -m steps.s6_frame_model.run frames --config config.full_local.yaml`，再 `python -m steps.s6_frame_model.run predict --config config.full_local.yaml`。
- `config.server.yaml`（`axes.deliver_version: 2`、`embedding.model` 指向士瑋的模型路徑）與 `config.full_local.yaml`（再加 `frames.designs: []`）是本機檔，沒有 commit。

## 踩過的坑

- 詞向量快取名稱與士瑋不同，161,445 個詞找不到向量：`embedding.model` 改成士瑋的路徑。
- 設計 B 的 mean_vector 比較組記憶體不足：`frames.designs: []` 跳過比較組。
- ours_context 訓練 CUDA 記憶體不足：改成分段計算。
- predict 記憶體不足：改成只讀需要的欄位。中斷時留下沒有說明檔的 `s6_predictions_v1.jsonl`、`s6_contributions_v1.jsonl`，先保留。

## 交接

- 下一步：開 PR；伺服器沒有 GPU，全量 ours_context 在棨翔的電腦上訓練。
- 交給誰／等誰：士瑋、建幃看全量結果；S8 可用 `s6_predictions_v2`。
- 需要誰先交什麼：無。

## 對規範文件的影響

無。

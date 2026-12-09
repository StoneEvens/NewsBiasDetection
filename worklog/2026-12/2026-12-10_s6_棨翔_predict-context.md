---
date: 2026-12-10
member: 棨翔
ai: Claude (Opus)
step: s6
status: 完成
branch: s6/棨翔-predict
commit: 未 commit
decisions: []
---

# S6 只用 train 學習、交付判斷結果，並以 ours_context（字詞權重與修飾詞）為預設模型

## 這次做了什麼

- Plan F part 0：S6 原本不看切分，設計 B、ours 模型、樣貌、設計 C 都用了所有有標籤的文章（含 valid、test）。新增 `frames.fit_splits: [train]`（不得含 test），我們的文章只用 train 學；最終模型也只用 train（cook_coders 用 Cook 的 train 182 篇）。設計 A 維持 Cook 自己的切分。
- Plan F：`predict` 部分與公開介面 `predict()`、`load_predictions()`。交付 `s6_predictions_v<n>.jsonl`、`s6_contributions_v<n>.jsonl`（各有說明檔），valid 報表；test 的標籤不讀。
- Plan G：`steps/s6_frame_model/context.py`，在固定的 ours 上學字詞權重（每個詞一個權重）與修飾詞（功能詞影響前後 4 個詞的軸分數），移植自 Plan E 的 stage 6b。`predict` 可選模型，ours_context 的解釋保留逐軸貢獻並加上每個框架權重最高的 10 個詞。
- valid 檢查通過後把預設改為 ours_context（`config.yaml` 的 `final_models` 與 `frames.predict.model`）。

## 結果與數字

- 原型，train 7,644 篇（學 6,115 篇、留 1,529 篇做早停、選 λ、cut-off、機率），詞彙 38,249、修飾詞 324；λ = 0.0001，最佳 epoch 13（共 21），GPU 約 1 分鐘。
- valid 2,182 篇（兩個模型都沒看過）：ours AUC 0.9284、micro-F1 0.709；ours_context AUC 0.9332、F1 0.725；差 AUC +0.0048 [+0.0035, +0.0061]、F1 +0.0153 [+0.0100, +0.0206]（成對 bootstrap 1,000 次）。
- 逐框架 F1：14 個裡 12 個上升，公平與平等 +0.036、健康與安全 +0.026、民意 +0.022；法律 −0.001、道德 −0.010（valid 只有 122 篇，在雜訊內）。
- 測試：`python -m pytest -q tests` 175 個全過（新增 test_context 4 個、test_predict 6 個、test_frames 1 個）。

## 決定與理由

- 先 ours、valid 通過才換成 ours_context（棨翔、士瑋、建幃同意，9 Dec）。
- ours_context 的 cut-off 與機率用留下的 20%（同 Plan E），不做五次訓練的 out-of-fold。
- 不重新擬合 main（Plan E stage 5b、6 顯示重擬合會降 AUC）。
- 沒選：注意力權重、self-attention、隱藏 pattern、清理過的否定軸（Plan E 都沒有增益或只增加複雜度）。

## 細節

- 指令：`python -m steps.s6_frame_model.run frames`，再 `python -m steps.s6_frame_model.run predict`（原型加 `--config config.prototype.yaml`，伺服器加 `--config config.server.yaml`）。
- 設定：`frames.context`（lambdas、lr、batch_articles、max_epochs、patience、held_share、device）、`frames.predict`（model、splits、contributions、top_axes）。
- 模型檔：`output/news/s6/models/ours_context.npz` 與 `.json`（含詞彙雜湊，S5 詞彙不同時拒絕）。
- valid 檢查：`output/news/s6/predict/valid_report_ours_context.csv`、`valid_compare.csv`。

## 踩過的坑

- 原本的 S6 讓 test 文章進了 ours 的訓練，Plan F part 0 修正；Plan E 的實驗數字也因此看過 valid、test，只能拿來比較各組。
- 伺服器上 S1 到 S5 的結果要放在 `output/news/`（Plan D 之後的資料夾），S5 要先跑一次 `deliver`（`deliver_version: 2`）產生詞層級檔。

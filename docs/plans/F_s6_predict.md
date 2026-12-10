# Plan F：S6 預測（原 step 9）

- 狀態：完成。8 Dec 核准並建好，commit `1529062`（S6預測），與 Plan G 一起合併進 `main`（10 Dec）。
- 負責人：棨翔。資料夾 `NewsBiasDetectionMain`（`main` 在 `a621762` 的 clone），分支 `s6/棨翔-predict`。
- 紀錄：worklog `2026-12-10_s6_棨翔_predict-context`（與 Plan G 同一份）。

## 為什麼

- S6 有模型但沒有文章的框架分數：`steps/s6_frame_model/__init__.py` 的 `predict()` 與 `load_predictions()` 還是空的。S7（E6a test 表現、E6b 解釋）與 S8（`pred_frames`）都要讀它們。
- 放在 S6 裡而不是另寫工具：其他步驟只能透過 `__init__.py` 讀 S6，另寫工具就得複製計分公式，可能與擬合的模型不一致。
- 原本的最終模型 `ours` 用了所有有標籤的文章，不管切分。AGENTS.md：模型凍結前不得使用 test 的標籤或結果；調參與 cut-off 只用 valid。

## Part 0：S6 只從 train 學

- S2 一開始就切分，但 `main` 上的 S6 沒看：設計 B 的 k-fold、`ours` 模型、樣貌、設計 C 與 halves 都用了所有有標籤的文章（原型 10,916 篇中有 1,090 篇 test、2,182 篇 valid）。
- 新設定 `frames.fit_splits: [train]`（含 `test` 會被拒絕）：我們的文章只讀 train，每個最終模型都只用 train 擬合（`cook_coders` 用 Cook 的 182 篇 train；`pooled` 用 Cook 的 train 加我們的）。設計 A 維持 Cook 自己的切分；Cook 的樣貌與人工檢查仍描述全部 274 篇。
- valid、test 的語言模型標籤留在 S4 給評估（E6a）用。模型的 `.json` 與 `info.json` 記錄 `fit_splits`。
- 在原型上重跑 S6，設計 B 改用 7,644 篇，數字略有變動，這才是誠實的數字。

## 做了什麼

```
python -m steps.s6_frame_model.run frames      # ours 模型，只用 train（Part 0）
python -m steps.s6_frame_model.run predict     # valid 與 test 的分數、標記、解釋
# config.yaml：frames.predict.splits／contributions／top_axes
```

1. **模型。** `ours`：blend 樣貌、Σ⁻¹、share cut-off（train 的 out-of-fold 分數），全部只用 train。predict 檢查模型的 `fit_splits` 不含它要計分的切分；train 的文章拿存下的 out-of-fold 分數，從不在樣本內計分。
2. **計分。** 選定切分（預設 valid、test）中 S5 有分數的每篇文章；計分不需要標籤。框架分數 = ((x − μ) / sd) · weights[frame]，過 cut-off 就標記；機率由 train 的 out-of-fold 分數對每個框架做一維 logistic 擬合。
3. **解釋。** 每條軸的貢獻 z_j × w_fj，加總正好等於框架分數（E6b）。交付物放每篇、每個標記框架的前 20 條軸；`contributions: full` 才給完整矩陣。
4. **交付。** `s6_predictions_v<n>.jsonl`（article_id、split、scores、probabilities、pred_frames、threshold、model_version、profile_version）與 `s6_contributions_v<n>.jsonl`，各附說明檔。`model_version` = `profile_version` = `ours-<模型檔 sha256 前 10 碼>`。`predict(microframe)` 用存下的模型為一篇文章計分。
5. **valid 報表。** valid 上每個框架與整體的 AUC、F1、標記比例：`output/<dataset>/s6/predict/valid_report.csv`。這個部分從不讀 test 標籤；test 表現由 E6a 在凍結的模型上跑一次。

## 結果

- 測試：Part 0 一個新測試（valid 與 test 不進設計 B、樣貌或 `ours`；含 test 的 `fit_splits` 被拒絕），兩個數字更新（`cook_coders` 120 到 80、`pooled` 219 到 179）；`tests/test_predict.py` 6 個（train-only 模型為 valid 與 test 計分；標記照 cut-off；貢獻加餘項等於分數；單篇 `predict()` 等於批次；`load_predictions()` 與 valid 報表；train 拿 out-of-fold 分數；Plan F 以前存的模型被拒絕）；237 個全過。
- 原型 valid（2,182 篇）：`ours` AUC 0.9284、F1 0.709。
- 全量 valid（38,024 篇，士瑋的資料）：`ours` AUC 0.9394、F1 0.742，與伺服器上的結果完全相同。

## 決定

- 只用 train 擬合（8 Dec，Part 0），不用 train + valid。
- cut-off 用模型自己的（train 的 out-of-fold 分數，share 規則），讓 valid 保持乾淨給評估。
- 交付物先只附說明檔，還沒有新的契約（要在 `common/contracts.py` 加契約時，先在 `decisions/` 寫提案）。
- 選項是設定，不是指令參數（共用的執行器不接受參數）。

## 留下的事

- S6 交付物的契約（`common/contracts.py`）。
- E6b 由建幃定義後，跑 S7 適用的節點。

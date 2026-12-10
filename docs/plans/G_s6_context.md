# Plan G：S6 模型加上字詞權重與修飾詞（ours_context）

- 狀態：完成。9 Dec 核准（士瑋、建幃同意），10 Dec 原型 valid 檢查通過後設為預設（`5025120`），同日全量檢查通過並修好記憶體問題（`5a5cb81`），合併進 `main`（10 Dec）。
- 負責人：棨翔。資料夾 `NewsBiasDetectionMain`，分支 `s6/棨翔-predict`。
- 紀錄：worklog `2026-12-10_s6_棨翔_predict-context`、`2026-12-10_s6_棨翔_predict-full-data`。

## 為什麼

- Plan E 選定 **main（blend）+ 詞權重 + 修飾詞**（階段 6b，9 Dec）：保留 S6 同意的樣貌、沒有隱藏 pattern，設計 B 比 main +0.0046 AUC、+0.013 F1（0.9313／0.729 對 0.9267／0.716），每個弱框架上升或持平，公平與平等最多（0.507 到 0.549）。
- 那些數字來自看過 valid 與 test 的試驗（Plan F part 0）。模型必須只用 train 重新擬合，並在 valid 上檢查後才能讓 S6 使用。
- 階段 7 的清理否定軸不在這個計畫裡：不提升預測，屬於解釋工作（新的 S5 軸組）。

## 做了什麼

```
python -m steps.s6_frame_model.run frames      # ours（main），final_models 列出 ours_context 時也建它
python -m steps.s6_frame_model.run predict     # frames.predict.model: ours | ours_context
```

1. **main 不變。** `ours`：blend 樣貌與 Σ⁻¹，用 train 的一般文章平均擬合。在新模型裡固定不動，不重擬（Plan E 階段 5b、6 顯示重擬會降低 AUC）。
2. **在 train 上學詞權重與修飾詞**（`steps/s6_frame_model/context.py`，PyTorch，從 Plan E 移植這兩部分）：每個內容詞一個權重 exp(ω)，在文章內 softmax；±4 個保留 token 內的功能詞改變內容詞的軸分數（每個功能詞一個強度、共用的距離輪廓，±1 固定為 1，與 sigmoid 的軸輪廓）。兩者都從無效果開始，所以訓練前模型等於 `ours`。文章讀法 = 修飾後詞軸分數的加權平均；框架分數 = main 對讀法的投影；整篇文章，沒有句子單位。
3. **訓練照 Plan E。** train 切一次 80% 學、20% 留下（seed 42）。Adam、學習率 0.01、每批 128 篇、最多 100 個 epoch、留下的 20% 連續 8 個 epoch 沒進步就停；衰減 λ 從 {0.0001, 0.001} 依留下的 loss 選。main 每個框架的 log-odds 重新縮放 (a, b) 用 train 的分數擬合。
4. **cut-off 與機率** 用留下的 20%：share 規則，加上每個框架一維 logistic 擬合。
5. **存檔** `models/ours_context.npz` 與 `.json`：main 的各部分、每個詞彙詞的 ω（附詞彙雜湊，S5 詞彙不同時拒絕）、修飾詞與輪廓、cut-off、校準、`fit_splits`、留下文章的 id、λ 與 epoch。
6. **predict。** `frames.predict.model` 選模型。`ours_context` 的讀法需要每篇文章的 tokens（S2）與 S5 的詞分數；逐軸貢獻仍是精確的（分數對讀法仍是線性），另外附上每個框架權重最高的 10 個詞。它學過的 train 文章不計分（留下的 20% 拿留下時的分數）。`predict()` 接受 `model="ours_context"` 與文章的 tokens。
7. **valid 檢查。** 兩個模型的 valid 報表（`predict/valid_report_ours_context.csv`），以及在同一批 valid 文章上 `ours_context` 對 `ours` 的配對 bootstrap（`predict/valid_compare.csv`，整體與每個框架）。test 不動。
8. **記憶體（全量時加上）。** `context.py` 把每批依詞數切成最多 `frames.context.max_batch_tokens`（預設 20000）的幾段，梯度累加，結果不變、GPU 記憶體有上限，每個 epoch 記錄留下的 loss；`predict.py` 只保留每篇文章的切分與 tokens，valid 標籤直接讀 S4。

## 結果

### 原型（10 Dec）

7,644 篇 train（留 1,529 篇）、38,249 個詞、324 個修飾詞；λ 0.0001，最佳 epoch 13（共 21），GPU 約 1 分鐘。valid 2,182 篇：

| | `ours` | `ours_context` | 差 [95% 區間] |
|---|---|---|---|
| 平均 AUC | 0.9284 | 0.9332 | +0.0048 [+0.0035, +0.0061] |
| micro-F1 | 0.709 | 0.725 | +0.0153 [+0.0100, +0.0206] |

逐框架 F1：14 個中 12 個上升；公平與平等 +0.036（0.518 到 0.553）、健康與安全 +0.026、民意 +0.022；法律 −0.001、道德 −0.010（valid 只有 122 篇，在雜訊內）。

### 全量（10 Dec，士瑋的資料，在棨翔的 PC 上用 GPU）

伺服器沒有 GPU。設定 `config.full_local.yaml`（延伸 `config.server.yaml`，`frames.designs: []` 跳過設計 B 的平均詞向量基準，它記憶體不足）。128,917 篇 train（留 25,783 篇）、161,445 個詞、325 個修飾詞；λ 0.0001，最佳 epoch 49（共 57）。`ours` 與伺服器的結果完全相同（cut-off 一致）。valid 38,024 篇：

| | `ours` | `ours_context` | 差 [95% 區間] |
|---|---|---|---|
| 平均 AUC | 0.9394 | 0.9458 | +0.0064 [+0.0061, +0.0067] |
| micro-F1 | 0.742 | 0.754 | +0.0125 [+0.0112, +0.0136] |

逐框架 F1：14 個中 13 個上升；公平與平等 +0.048（0.511 到 0.560）、健康與安全 +0.026、文化認同 +0.023、民意 +0.022、經濟 +0.021；只有道德 −0.005。交付 `s6_predictions_v2`、`s6_contributions_v2`。

### 測試

`tests/test_context.py` 5 個：起點與 main 完全相同；詞權重與修飾詞等於明寫的形式；梯度到達每個部分；從 train 擬合到 valid、test 預測的完整流程；分段的梯度與分數等於整批。S6 的測試 30 個全過。

## 決定

- 同一個分支（9 Dec）。
- 預設先維持 `ours`，valid 檢查通過才換成 `ours_context`（10 Dec 換：`final_models: [ours, ours_context, cook_coders]`、`frames.predict.model: ours_context`）。
- cut-off 用留下的 20%（同 Plan E），不做五次訓練的 out-of-fold。
- 伺服器跑之前告訴士瑋與建幃：S6 的模型改了，樣貌沒改。
- 單一語言模型的標籤（原型，10 Dec 檢查）：gemma 的標籤比投票好學一點（F1 約 +0.02），但與 Cook 人工標注的一致度較低（test F1 0.670，投票 0.714），所以訓練目標維持投票。

## 留下的事

- 全量的 `ours_context` 在棨翔的 PC 上訓練（伺服器沒有 GPU，CPU 很慢）。
- 中斷時留下的 `s6_predictions_v1.jsonl`、`s6_contributions_v1.jsonl`（沒有說明檔）暫時保留在全量資料的 `news/s6`。

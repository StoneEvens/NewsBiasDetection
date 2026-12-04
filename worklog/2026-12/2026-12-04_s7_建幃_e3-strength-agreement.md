---
date: 2026-12-04
member: 建幃
ai: Codex
step: s7
status: 完成
branch: EVAL
commit: 未 commit
decisions: [D-029_e3-frame-agreement.md]
---

# E3 直接比較雙模型 0–3 強度

## 這次做了什麼

- 增加 E3 的 `--strength-agreement`。依文章和框架對齊雙模型的原始強度，用有序 Krippendorff’s α 和線性加權 Cohen’s κ 各評估一次，並保留逐框架及整體 4×4 配對表。

## 結果與數字

- 正式 `s4_frames_llm_v2.jsonl` 的 185,252 篇皆完整，合計 2,593,528 對。整體有序 α 0.715139、線性加權 κ 0.642506。完全同分 72.64%，差一級以內 95.36%。
- `output/s7/` 輸出 `s7_e3_result_v3.json`、`s7_e3_metrics_v3.jsonl`、`runs/20261204_225044_915625_E3.csv` 與說明報告 `s7_e3_strength_report_v3.md`。60 列指標契約通過，S7 原生測試 22 項通過。

## 決定與理由

- α 用標註者合併後的等級頻次計算有序距離。κ 採線性權重，每多差一級增加同幅度扣分。兩種係數都使用原始 0–3 分。舊二元版本是另一套計算尺度。

## 細節

- 在 Stone repo 根目錄執行 `python -m steps.s7_eval.run E3 --strength-agreement --input ../../nbd_data/nbd_data/s4/s4_frames_llm_v2.jsonl --output-dir output/s7`。
- 契約檢查 `python -m common.check s7_metrics output/s7/s7_e3_metrics_v3.jsonl`。

## 交接

- 本次評的是合併前評分。最終 S4 標籤的效度比較使用保留的人工標籤，另行執行。

## 對規範文件的影響

- 研究方法第 7 節 E3 可補記原始強度尺度、兩個一致性係數及 4×4 計數。

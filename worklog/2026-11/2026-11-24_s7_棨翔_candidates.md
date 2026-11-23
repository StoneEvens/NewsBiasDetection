---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: s7
status: 進行中
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-014_metrics.md]
---

# S7 評估工具：原型裡可沿用的檢查

## 這次做了什麼

- 沒有改 `steps/s7_eval/`（建幃負責）；列出原型 S6 已在算、可放進評估節點的檢查。

## 結果與數字

- E4 候選：隨機軸對照（S6 的 `random_sets: 20`，輸出在 `output/s6/`）。
- E5 候選：essence 的 bootstrap 區間與穩定度（`frame_profiles.csv`）。
- E6a 候選：對 final labels 與每位標注者的 F1（`coders.csv`），學習曲線（`evaluation.csv`）。

## 決定與理由

- 衡量方式由建幃定案，這裡只提供來源。

## 細節

- 函式：`steps/s6_frame_model/frames.py` 的 `coder_comparison`、`mean_auc`、`f1_score`、`cutoffs`。

## 踩過的坑

- 無。

## 交接

- 下一步：建幃決定 E4 到 E6a 要不要沿用；需要時在 S6 的 `__init__.py` 公開這些函式。
- 交給誰／等誰：建幃
- 需要誰先交什麼：無

## 對規範文件的影響

- 無。

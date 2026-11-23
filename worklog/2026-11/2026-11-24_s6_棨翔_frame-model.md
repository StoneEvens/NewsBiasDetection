---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: s6
status: 進行中
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-010_s6-blend-essence.md, D-012_axis-sets.md, D-013_no-pooling.md, D-014_metrics.md, D-015_explain-by-essence.md, D-016_split-rule-handoff.md]
---

# S6 框架模型：混合 essence、加權投影、設計 A 與 B

## 這次做了什麼

- 原型的 frames（8-2）只搬最終設計到 `steps/s6_frame_model/`。

## 結果與數字

- 設計 A（Cook train+dev → Cook test，113 條軸）：AUC 0.864 [0.821, 0.898]，micro-F1 0.653 [0.589, 0.711]；對兩位標注者 0.600、0.598（標注者彼此 0.659）。新結構在 PC 上重跑，所有評估結果與原型相同。
- 設計 B（我們的 9,850 篇，5 折，1,000 條軸）：AUC 0.924，F1 0.717 [0.712, 0.722]；語言模型投票在 Cook test 上 0.714。
- k（經驗貝氏）：A 16.2、B 15.6。隨機軸：B 有 45%、A 有 85% 的隨機軸組高於我們的軸。

## 決定與理由

- 混合 essence 與 k（D-010）、不合併資料集（D-013）、指標（D-014）、解釋（D-015）。
- 試過沒採用：依可靠度加權、intensity 加權（文章或詞）、每邊最少 3 篇以下、F1 cut-off、合併訓練。

## 細節

- 指令：`python -m steps.s6_frame_model.run`。
- 輸出：`output/s6/`（`evaluation.csv`、`coders.csv`、`frame_profiles.csv`、`frame_essence_top20.csv`、`models/ours.npz`、`models/cook_coders.npz`）。
- 分數：w = Σ⁻¹e（Ledoit-Wolf），cut-off 依 share。
- 所有試驗：原型 `docs/plans/08_frames.md`（`framing-analysis` 的 tag `prototype-2026-11-24`）。

## 踩過的坑

- Cook 的學習曲線到 217 篇仍在上升；Cook 上的落差主要來自模型與人工對框架定義的不同。

## 交接

- 下一步：實作 `predict()`（含每條軸的 contribution，E6b）與 `load_profiles()`、`load_predictions()`（原型的 step 9）；決定是否改用 S2 的 split（D-016）。
- 交給誰／等誰：棨翔
- 需要誰先交什麼：無

## 對規範文件的影響

- 方法定稿 S6：essence 與評估設計（D-010、D-013）。

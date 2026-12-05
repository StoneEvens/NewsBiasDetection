---
date: 2026-12-05
member: 建幃
ai: Codex
step: s7
status: 完成
branch: EVAL
commit: 未 commit
decisions: []
---

# E3 以 interval α 重算框架強度一致性

## 這次做了什麼

- 讀正式 `s4_frames_llm_v2.jsonl` 的原始 `votes`，核對文章 ID 唯一性，重建兩模型的 4×4 評分矩陣。
- 在 `output/s7/s7_e3_strength_report_v4.md` 報告整體、逐框架 interval α，並以 v3 的有序 α 作對照。

## 結果與數字

- 185,252 篇全數納入，共 2,593,528 對評分。整體 interval α 0.761614，v3 有序 α 0.715139。
- 重算的 15 張矩陣與 v3 JSON 一致。預期分歧另以合併評分樣本變異數的兩倍核對。
- v4 報告補入逐模型以 `≥ 2` 二元化後的 binary α。整體為 0.655963，整體與 14 個逐框架值均與 v2 結果相符。

## 決定與理由

- 用分數差平方計算 interval α，結果以 v4 Markdown 報告交付。v4 報告記錄公式及來源雜湊，S7 CLI 維持既有評估方式。

## 交接

- 由建幃統整兩種 α 的距離定義及結果。最終 S4 標籤的人工效度對照另行評估。

## 對規範文件的影響

- 無。是否採用 interval α 作為正式指標仍待團隊確認。

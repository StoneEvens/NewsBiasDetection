---
id: D-029
title: S8 媒體藍綠分組採用 square.news 的認知調查分組
status: 已定案
date: 2026-12-07
decided_by: 彥勳（S8 統籌）
steps: [s8]
---

# D-029 S8 媒體藍綠分組採用 square.news 的認知調查分組

## 背景

S8 延伸分析要比較藍、綠、中間媒體的框架、microframe 與議題。S2 的 `camp` 是蒐集時的工作標籤
（`steps/s2_preprocess/resources/outlets.tsv`），藍營只有中天，而中天只有 2026 年的 4,336 篇，藍綠比較會和年份混在一起；
TVBS 被標成 commercial，沒有出處。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| square.news 三組（台大動態民調平台 2026-10，切點 ±0.3） | 有可引用的來源與連續分數；TVBS 歸偏藍，藍營有完整年份的媒體 | 量的是受訪者的認知，不是內容；單一時點 |
| S2 `camp` | 已在資料裡 | 沒有出處；藍營只有中天（只有 2026） |

## 決定

用 square.news 的三組：偏藍 中天（−0.72）、TVBS（−0.42）；中間 ETtoday 新聞雲（−0.09）、中央社（+0.08）、公視（+0.20）；
偏綠 自由時報（+0.69）、三立（+0.77）。連續分數一併使用，S2 `camp` 只當對照。數字在
`steps/s8_analysis/yanxun/square_news_lean.csv`，方法與結果見 `docs/evaluation/lean_analysis.md`。

## 影響

- 程式：`steps/s8_analysis/yanxun/lean_analysis.py`。
- 下游步驟：無（S8 終端分析）；S2 的 `camp` 不改。
- 文件：《研究方法定稿》第 8 節若寫藍綠比較，需註明分組來源與「認知不是內容」（待更新）。

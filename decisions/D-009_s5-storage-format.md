---
id: D-009
title: S5 文章分數的儲存格式沿用原型
status: 提議
date: 2026-11-24
decided_by: 棨翔（S5 負責人）
steps: [s5, s6, s7]
---

# D-009 S5 文章分數的儲存格式沿用原型

## 背景

協作規範把 S5 文章分數格式列為待定案。原型已有一套格式，S6 直接讀。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 長表（article_id, axis_id, feature, value） | 與契約的依賴鍵一致 | 12,424 篇 × 1,023 軸 × 2 約 2,500 萬列，讀寫慢 |
| 矩陣 + 索引檔（採用） | 原型已用；小、快 | 要另外對照列與欄 |

## 決定

`output/s5/score/`：`bias.npy`、`intensity.npy`（文章 × 軸，float32），列順序同 `docs.csv`（`doc_id`、outlet、month），欄順序同 `axes.csv`；`word_scores.npy`（詞 × 軸）。語意軸定義是 CSV（`steps/s5_microframe/resources/axes/`）。`load_scores()` 之後依這個格式實作，回傳矩陣與索引。

## 影響

- 程式：`steps/s5_microframe/`
- 下游：S6 讀這些檔；S7 的 E4
- 文件：協作規範 S5（待補欄位）

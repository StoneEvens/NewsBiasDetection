---
id: D-012
title: 語意軸集合：設計 A 用暫定框架集，設計 B 用 top 1,000
status: 提議
date: 2026-11-24
decided_by: 棨翔（S5、S6 負責人）
steps: [s5, s6]
---

# D-012 語意軸集合：設計 A 用暫定框架集，設計 B 用 top 1,000

## 背景

原始的反義詞候選有 7,556 條。`tools/axis_preparation/prepare_axes.py`（軸準備工具）依極點相似度、重複、高度相關（|r| > 0.8）合併與分散度排序篩選；人工審閱刪掉 67 條。每條軸約需 1.5 篇有標籤的文章，Cook 只有 217 篇訓練文章。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 全部用 1,000 條 | 資料多時表現最好 | Cook 的資料撐不起 |
| A 用暫定框架集 113 條，B 用 top 1,000（採用） | 各設計配合資料量 | 兩套軸 |

## 決定

設計 A（Cook → Cook）：`axes_zh_frame_provisional.csv`（113 條）；設計 B（我們的文章）：`axes_zh_top1000.csv`（top 1,000 扣掉審閱刪除的）；S5 計分用兩者聯集 `axes_zh_v2.csv`（1,023 條）。每次加跑 20 組隨機軸對照。框架集之後與組員人工挑選（`review_sets.csv`）確定。

## 影響

- 程式：`config.yaml` 的 `axes.file`、`frames.axis_sets`；`steps/s5_microframe/resources/axes/`
- 結果：設計 B 中隨機軸有 45% 高於我們的軸，設計 A 為 85%：軸的角色是解釋，不是提高分數

---
id: D-016
title: S2 split 欄位的暫定規則（交接待定）
status: 已取代（被 D-019 取代）
date: 2026-11-24
decided_by: 士瑋（S2 規則）；棨翔（S6 如何使用）
steps: [s2, s6]
---

# D-016 S2 split 欄位的暫定規則（交接待定）

## 背景

協作規範要求 S2 交付 70/15/15 的 train/valid/test，以 dup_group 為單位，seed 42。原型的設計 B 用全部有標籤文章做 5 折交叉驗證，設計 A 用 Cook 自己的切分。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| S6 改用 split：train+valid 內交叉驗證，test 最後跑一次 | 符合「test 只跑一次」 | 設計 B 報告的數字會變（test 較小） |
| S6 暫時沿用原型（目前） | 原型數字可重現 | split 欄位暫時沒被 S6 使用 |

## 決定

暫定：S2 交付檔照規範寫 split（`steps/s2_preprocess/deliver.py`：70/15/15，dup_group 為單位，依 outlet × month 分層，seed 42；dup_group = 清理後全文去空白相同者）。S6 暫時沿用原型的評估。待士瑋確認 S2 的規則、棨翔決定 S6 是否改用。

## 影響

- 程式：`steps/s2_preprocess/deliver.py`、`config.yaml` 的 `preprocess`
- 文件：協作規範第 3 節 s2_articles（已符合）

---
id: D-011
title: S4 與 S6 用 share cut-off；F1 cut-off 試過後擱置
status: 提議
date: 2026-11-24
decided_by: 棨翔（提議），F1 cut-off 由組員提出
steps: [s4, s6]
---

# D-011 S4 與 S6 用 share cut-off；F1 cut-off 試過後擱置

## 背景

決定一篇文章有沒有某個框架需要門檻。share（PCut）讓每個框架被標的比例等於 Cook 標注者的比例；組員提出依 F1 最佳化的門檻。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| share（採用） | 各框架比例合理 | 不直接最大化 F1 |
| F1 最佳化 | 我們的文章上 F1 由 0.71 升到 0.758 | 每篇平均標 3.2 個框架（share 是 2.4），Quality of life 標了 53%；對 Cook 標注者沒有改善 |

## 決定

`llm_labels.cutoff: share`。F1 cut-off 保留為設定值（`cutoff: f1`），不刪。

## 影響

- 程式：`steps/s4_frames/llm_labels.py`、`config.yaml`
- 細節：S4、S6 的工作紀錄

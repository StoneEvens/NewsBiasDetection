---
id: D-014
title: 主要指標對 final labels，另報對每位標注者
status: 提議
date: 2026-11-24
decided_by: 棨翔（提議）
steps: [s6, s7]
---

# D-014 主要指標對 final labels，另報對每位標注者

## 背景

Cook 的 final labels 由兩位標注者整合而來；我們的 final labels 來自兩個模型的投票。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 只報 final labels | 簡單 | 看不出與單一標注者的差距 |
| final labels 為主，另報每位標注者（採用） | 可與標注者彼此的一致性（0.659）比較 | 表格較多 |

## 決定

主要指標是對 final labels 的 micro-F1 與 mean AUC；論文另報對每位標注者的 F1（`coders.csv`）。注意：標注者對 final 約 0.82，因 final 由他們產生而偏高。

## 影響

- 程式：`frames.py` 的 `coder_comparison()`
- S7：E6a 可沿用

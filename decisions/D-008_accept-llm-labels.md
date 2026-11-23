---
id: D-008
title: 接受語言模型的框架標籤作為訓練標籤
status: 提議
date: 2026-11-24
decided_by: 棨翔（提議）
steps: [s4, s6]
---

# D-008 接受語言模型的框架標籤作為訓練標籤

## 背景

人工標注成本高。原型用兩個本機模型（`qwen/qwen3.5-9b`、`google/gemma-4-e4b`，都不開 thinking）依 codebook 給每個框架 0 到 3 的強度，取平均後用 share cut-off 決定有無。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 只用人工標籤 | 最可信 | 量太少，Cook 只有 274 篇 |
| 語言模型投票（採用） | 可標上萬篇；在 Cook 上接近人工 | 模型對框架的定義與人工不同（S6 在 Cook 上的落差主要來自這裡） |

## 決定

接受模型投票的標籤。依據：在 Cook 的 274 篇上，投票對 final labels 的 micro-F1 0.677（AUC 0.880），兩位標注者彼此 0.652；在 Cook test 上投票 0.714。理由之一：我們提出的方法若能預測 AI 標的框架，應也能預測人標的。

## 影響

- 程式：`steps/s4_frames/llm_labels.py`
- 細節與數字：S4 的工作紀錄；原型 `docs/plans/08_frames.md`（`framing-analysis` 分支的 tag `prototype-2026-11-24`）
- 文件：方法定稿 S4 節（待更新）

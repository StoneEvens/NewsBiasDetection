---
id: D-017
title: S3、S4 契約欄位與原型不同（交接待定）
status: 已取代（被 D-020、D-022 取代）
date: 2026-11-24
decided_by: 彥勳（契約維護）
steps: [s3, s4]
---

# D-017 S3、S4 契約欄位與原型不同（交接待定）

## 背景

`common/contracts.py` 的 S3 契約假設兩個模型的 CAP 代碼（`cap_code_gpt`、`cap_code_gemma`、`cap_code`、`agree`、`in_scope`、`analysis_value`），S4 契約假設框架代碼（`frames` 為 1 到 15 的整數、`votes`、`agreement`）。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 原型改成契約格式 | 契約不用改 | 要換主題方法與框架表示 |
| 契約加入原型格式（不刪原本的） | 原型可交付 | 要彥勳同意 |

## 決定

未改 `contracts.py`。原型的 S3 輸出（`output/s3/topics.csv`：`doc_id`、`set`、`topic`、`group` 等）與 S4 輸出（`output/s4/llm_labels/vote_*.csv`：每個框架的平均強度與有無，框架用名稱）目前過不了這兩個契約。待彥勳決定。

## 影響

- 程式：`common/contracts.py`（未改）
- 相關：D-005（框架名稱）、D-007（全部主題）

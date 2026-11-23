---
id: D-010
title: S6 框架 essence：主題內 essence 與整體 essence 加權混合，k 用經驗貝氏估計
status: 提議
date: 2026-11-24
decided_by: 棨翔（S6 負責人）
steps: [s6]
---

# D-010 S6 框架 essence：主題內 essence 與整體 essence 加權混合，k 用經驗貝氏估計

## 背景

每個框架的 essence 是有、無這個框架的文章在各軸上的平均差。框架常和主題綁在一起（例如 Political 多在政治新聞），直接相減會混入主題差異。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 整體 essence（today） | 資料最多，最穩 | 混入主題差異 |
| 主題內 essence（within_topic） | 去掉主題差異（等同主題固定效果） | 小框架資料不夠時不穩 |
| 加權混合（採用） | 資料多時靠主題內、少時靠整體 | 多一個參數 k |

## 決定

essence = λ × 主題內 essence + (1 − λ) × 整體 essence，λ = W / (W + k)。W 是主題內的有效資料量（每個主題兩邊各至少 3 篇的格子，權重 n1·n0/(n1+n0)）。k 每次擬合時用經驗貝氏估計，所有框架共用一個 k（k = σ² / τ²）。原型估得 k ≈ 16（設計 A 16.2，設計 B 15.6）。試過但沒採用：依可靠度加權、文章或詞的 intensity 加權、降低每邊最少篇數。

## 影響

- 程式：`steps/s6_frame_model/frames.py`（`Projection`、`essence: blend`、`blend_k: estimate`）
- 試驗結果：原型 `docs/plans/08_frames.md`（`framing-analysis` 分支的 tag `prototype-2026-11-24`）與 axis report（Claude Docs）

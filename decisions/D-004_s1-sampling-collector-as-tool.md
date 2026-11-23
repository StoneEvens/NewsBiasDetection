---
id: D-004
title: S1 改為取樣步驟，新聞蒐集程式改為流程外的工具
status: 提議
date: 2026-11-24
decided_by: 棨翔（提議），彥勳確認
steps: [s1]
---

# D-004 S1 改為取樣步驟，新聞蒐集程式改為流程外的工具

## 背景

原本的重整指示把蒐集程式搬到 `steps/s1_collect/`。蒐集已完成，只在伺服器上跑；流程實際讀的是從資料庫選出的樣本（原型的 step 1 load：依月份與媒體取樣、排除不可用的文章）。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 蒐集程式當 S1（原指示） | 結構與指示一致 | S1 沒有流程內的工作；取樣規則沒有歸屬 |
| 蒐集程式放 `tools/news_collection/`，S1 = 取樣（採用） | S1 有明確輸出（`output/s1/articles.jsonl.gz`），S2 從這裡讀；蒐集程式與流程分開 | S1 的執行方式與原指示不同，伺服器排程要改路徑 |

## 決定

蒐集程式（`twnews/`、`collect.py`、`report.py`、41 個離線測試）用 `git mv` 搬到 `tools/news_collection/`，指令改成在 repo 根目錄執行 `python tools/news_collection/collect.py`。S1 是原型的 load：讀 `news.sqlite`（唯讀），沿用蒐集程式的 `usable()` 與 `report.select_parts()` 判斷可用文章，依 `load.per_month`（目前 1000）、`load.full_months`（`2026-01`）、`seed 42` 取樣。

## 影響

- 程式：`tools/news_collection/`、`steps/s1_collect/`、`config.yaml` 的 `fetcher`、`load` 段
- 下游：S2 讀 `output/s1/`
- 文件：協作規範 S1 的交付物與 `AGENTS.md` 第 1 節（已在 `AGENTS.md` 註明）；伺服器上的排程改成 `python tools/news_collection/collect.py`

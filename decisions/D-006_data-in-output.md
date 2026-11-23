---
id: D-006
title: 資料放 repo 下的 output/，NBD_DATA 可改到別處
status: 提議
date: 2026-11-24
decided_by: 棨翔（提議），彥勳確認
steps: [all]
---

# D-006 資料放 repo 下的 output/，NBD_DATA 可改到別處

## 背景

原指示的資料位置是共用 Drive 的 data 資料夾，用 `NBD_DATA` 指過去，預設 `data/`。不是每個人都能讓程式直接寫進 Drive。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| Drive + NBD_DATA（原指示） | 大家看得到同一份資料 | 要同步工具；寫入慢 |
| repo 下 `output/`，`NBD_DATA` 可覆蓋（採用） | 不用設定就能跑；原型的路徑規則照用 | 共用要另外上傳 |

## 決定

`common/paths.data_root()` 預設 `output/`（已在 `.gitignore`），設了 `NBD_DATA` 就用它。每個步驟寫 `output/<步驟>/`，有多個部分的步驟一部分一個子資料夾（`common/config.py` 的 `STEP_DIRS`）；交付檔照協作規範命名（例如 `output/s2/s2_articles_v1.jsonl`）。流程外的工具（新聞蒐集、Cook 全文、軸準備）的結果放 `data/`（`config.yaml` 的 `data_dir`，也不進版控），與流程的輸出分開。

## 影響

- 程式：`common/paths.py`、`common/config.py`
- 文件：`AGENTS.md` 第 3 節（已改）、協作規範第 1 節「存放位置」（待更新）

---
id: D-002
title: repo 依步驟分資料夾，步驟之間只透過公開介面呼叫
status: 已定案
date: 2026-11-14
decided_by: 彥勳
steps: [all]
---

# D-002 repo 依步驟分資料夾，步驟之間只透過公開介面呼叫

## 背景

原本 repo 只有資料蒐集（S1）的程式，放在根目錄。S2 之後由不同人平行開發，
需要每個步驟各自乾淨、可以互相呼叫，又不會因為格式不同或互改程式而卡住。

## 決定

- 每個步驟一個資料夾：`steps/s1_collect` 到 `steps/s8_analysis`。
- 每個步驟的 `__init__.py` 是公開介面（例如 `load_articles()`、`in_scope_ids()`、`predict()`），
  其他步驟只能 import 這裡的名稱；測試 `test_steps_only_use_public_api` 會擋跨步驟 import 內部模組。
- 共用的東西放 `common/`：資料路徑（`paths.py`）、讀寫與說明檔（`io.py`）、
  I/O 契約與交付前檢查（`contracts.py`、`check.py`）、框架代碼表（`frames.py`）。
- 資料位置用環境變數 `NBD_DATA`，預設 repo 下的 `data/`（不進版控）。
- S1 的程式搬到 `steps/s1_collect/`，指令改成在 repo 根目錄執行
  `python steps/s1_collect/collect.py`，41 個離線測試照常通過。

## 影響

- 程式：S1 的執行路徑改變，舊的 `python collect.py` 要改成 `python steps/s1_collect/collect.py`
- 下游步驟：S5、S6 的格式定案後，實作各自 `__init__.py` 裡的 load 函式，簽名不變
- 文件：協作規範第 1 節「存放位置」已寫明程式碼每個步驟一個模組，不需要改

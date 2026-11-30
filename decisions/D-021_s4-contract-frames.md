---
id: D-021
title: S4 契約：框架用名稱，frames 放強度最高的 3 個、frames_all 放全部；votes、agreement 暫為 null
status: 已定案
date: 2026-11-30
decided_by: 襄茗（S4 負責人）的現行設定為定案版本；士瑋整理成契約
steps: [s4, s6, s7, s8]
---

# D-021 S4 契約：框架用名稱，frames 放強度最高的 3 個、frames_all 放全部；votes、agreement 暫為 null

取代 D-017 中 S4 的部分（S3 的部分見 D-019）。

## 背景

- `common/contracts.py` 的 s4_frames_llm 要求 `frames` 為代碼 1 到 15、每篇最多 3 個，以及 `votes`（dict）、`agreement`（數字）。原型的輸出用框架名稱（D-005），每篇的框架數沒有上限，所以交不出契約格式（D-017）。
- 兩模型投票（D-020）在 185,252 篇中有 43,073 篇（23.3%）判定超過 3 個框架，最多 12 個。
- 協作規範與 repo 都沒有定義 `votes`、`agreement` 的內容，只規定型別。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 只留 3 個框架 | 符合原契約 | 丟掉 23.3% 文章的其餘框架 |
| 放寬上限 | 不丟資訊 | 下游依賴「最多 3 個」的地方要改 |
| 兩個欄位（選這個） | `frames` 照原契約最多 3 個；`frames_all` 保留全部 | 多一個欄位 |

## 決定

1. 框架用名稱（`common.frames.FRAME_NAMES`，D-005）。契約的框架檢查改為接受名稱（舊的代碼 1 到 15 仍接受）。
2. `frames`：投票判定使用的框架中，兩個模型平均強度最高的至多 3 個；強度相同時依 `FRAME_KEYS` 的順序。
3. `frames_all`（新增必要欄位）：投票判定使用的全部框架，依平均強度由高到低，沒有上限。
4. `votes`、`agreement`：還沒有定義，契約改為允許 null，交付檔暫為 null。之後定義時升版本。
5. 任一模型沒有答案的文章不放進交付檔。
6. 投票規則沿用 S4 現行設定（`vote: mean`，cut-off 以 share 在 Cook train+dev 上擬合，`present_at: 2`）。

## 影響

- 程式：`common/contracts.py`（`frame_codes_valid` 接受名稱、可不設上限；s4_frames_llm 加 `frames_all`，`votes`、`agreement` 可為 null），`steps/s4_frames/deliver.py`（新增），`run.py` 加 `deliver`，`__init__.py` 匯出 `run_deliver`；`tests/test_contracts.py`、`tests/test_llm_labels.py`。
- 下游步驟：S6、S7、S8 讀 `load_frames_llm()`；要最多 3 個框架用 `frames`，要全部用 `frames_all`。
- 文件：協作規範第 3 節 s4_frames_llm 的欄位（名稱、`frames_all`、`votes`、`agreement` 暫為 null）與 `frame_code` 改為名稱，待更新（由彥勳寫回）。

---
id: D-022
title: S4 契約：框架用名稱，frames 放強度最高的 3 個、frames_all 放全部；votes 放各模型的強度，agreement 暫為 null
status: 已定案
date: 2026-11-30
decided_by: 襄茗（S4 負責人）的現行設定為定案版本；士瑋整理成契約
steps: [s4, s6, s7, s8]
---

# D-022 S4 契約：框架用名稱，frames 放強度最高的 3 個、frames_all 放全部；votes 放各模型的強度，agreement 暫為 null

取代 D-017 中 S4 的部分（S3 的部分見 D-020）。

## 背景

- `common/contracts.py` 的 s4_frames_llm 要求 `frames` 為代碼 1 到 15、每篇最多 3 個，以及 `votes`（dict）、`agreement`（數字）。原型的輸出用框架名稱（D-005），每篇的框架數沒有上限，所以交不出契約格式（D-017）。
- 兩模型投票（D-021）在 185,252 篇中有 43,073 篇（23.3%）判定超過 3 個框架，最多 12 個。
- 《交付協議》S4a 節定義 `votes` 為「每個模型的原始標籤」（例如 `{"gpt": [1, 4], "gemma": [1]}`）、`agreement` 為「模型間一致程度（0–1）」，但沒有說原始標籤怎麼來、一致程度怎麼算。現行做法的模型原始輸出不是標籤清單，而是 14 個框架各自的強度（0–3，S4 原型的設計）。repo 裡沒有任何步驟讀這兩個欄位（S6 讀 `vote_ours.csv` 的 0/1；E3、E4 尚未實作）。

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
4. `votes`（v2 起）：每個投票模型對 14 個框架的強度（0 沒有、1 順帶提及、2 明確使用、3 核心），鍵沿用協議範例 `gpt`、`gemma`，例如 `{"gpt": {"Economic": 2, ...}, "gemma": {...}}`。選完整強度而不是「強度 >= 2 的清單」：保留原始輸出，下游要哪個門檻都能自己算；之後與組員確認。
5. `agreement`：計算方式尚未定，契約允許 null，交付檔暫為 null；定了之後升版本。v1 的 `votes` 也是 null。
6. 任一模型沒有答案的文章不放進交付檔。
7. 投票規則沿用 S4 現行設定（`vote: mean`，cut-off 以 share 在 Cook train+dev 上擬合，`present_at: 2`）。

## 影響

- 程式：`common/contracts.py`（`frame_codes_valid` 接受名稱、可不設上限；s4_frames_llm 加 `frames_all`，`votes`、`agreement` 可為 null），`steps/s4_frames/deliver.py`（新增），`run.py` 加 `deliver`，`__init__.py` 匯出 `run_deliver`；`tests/test_contracts.py`、`tests/test_llm_labels.py`。
- 下游步驟：S6、S7、S8 讀 `load_frames_llm()`；要最多 3 個框架用 `frames`，要全部用 `frames_all`。
- 文件：協作規範第 3 節 s4_frames_llm 的欄位（名稱、`frames_all`、`votes`、`agreement` 暫為 null）與 `frame_code` 改為名稱，待更新（由彥勳寫回）。

> 2026-12-04：模型欄位的名稱（gpt／gemma）已由 D-024 取代，改依 config 的模型鍵命名；其餘不變。

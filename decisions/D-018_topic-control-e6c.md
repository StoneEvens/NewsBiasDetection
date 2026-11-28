---
id: D-018
title: Topic Control 評估節點改名 E6c
status: 已定案
date: 2026-11-28
decided_by: 使用者於本次對話明確指定
steps: [s7]
---

# D-018 Topic Control 評估節點改名 E6c

## 背景

原工具把 Topic Control 命名為 E6a_topic_control，使用者要求獨立改名為 E6c。

## 決定

- CLI 與 NODES 的正式名稱使用 `E6c`，Metric 的 node 也使用 E6c。
- CSV 以 `_E6c.csv` 結尾；新交付檔使用 `s7_e6c_metrics_vN.jsonl` 與 `s7_e6c_result_vN.json`。
- 新名稱版本從 v1 起算；舊 topic_control 結果不覆蓋、不搬移。
- 上游輸入仍為 `s6_topic_control_vN.json`，內容、框架順序與評估公式不變。
- 保留舊 Python 函式名稱 `e6a_topic_control` 作相容 alias；舊 CLI 節點名稱不再列入 NODES。
- evaluation_v2 提供 `eval_e6c.py` 作正式 import 入口，舊 `eval_e6a_topic_control` import 保留相容。

## 影響

- S7 的 run.py、nodes.py、終端標籤、輸出檔名、README 與測試同步更新。
- 方法文件與協作規範若仍將 Topic Control 列作 E6a 補充，建議對應更新為 E6c；本次未直接修改 Google Doc。
- 不變更 common/contracts.py 的必要欄位或上游 S6 介面，不宣稱一般 E6a 分類節點已接線。

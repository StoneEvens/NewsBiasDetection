---
id: D-027
title: 本機原型樣本的驗證跑法：隨機切分、config.prototype.yaml
status: 已定案
date: 2026-12-04
decided_by: 棨翔
steps: [s2, s3, s4]
---

# D-027 本機原型樣本的驗證跑法：隨機切分、config.prototype.yaml

## 背景

Plan C 要先在本機用原型的 12,544 篇（udn 排除後 10,976 篇）把 S2–S6 照契約跑一次，確認後才到伺服器跑全量。原型樣本只有 2026-01..2026-10，D-019 的固定切點（2025-03、2026-05）讓 train 為 0；沒有任何月份切點能落在 70/20/10 ±2%（最接近 68/24/8）。本機也只有 LM Studio，沒有 vLLM。

## 決定

1. 新設定 `preprocess.split_method: month | random`，預設 `month`（D-019 不變）。`random` 以 seed 隨機抽成 `split_ratios`，同一個 `dup_group` 整組抽在一起；說明檔記錄方法。本機的 test 不比 train 晚，S7 依時間的檢查在本機沒有意義。
2. 設定檔可用 `extends: <檔>`，只寫與基底不同的設定（`common/config.py` 的 `load_config`）。本機的設定在 `config.prototype.yaml`：隨機切分、CAP 用 LM Studio 的 Qwen + Gemma（`backend: lmstudio`）、S4 標注全部文章（`per_month: all`）。
3. S3 的 CAP 可以用 LM Studio（原生 API、thinking 關閉）；先送一個請求讓模型載入再並行，失敗的請求下次重跑會再問。

## 影響

- 程式：`steps/s2_preprocess/deliver.py`（`split_random`）、`common/config.py`、`steps/s3_topics/cap.py`、`config.yaml`、`config.prototype.yaml`（新增）。
- 下游步驟：無。
- 文件：無。

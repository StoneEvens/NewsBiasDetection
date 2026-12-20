---
date: 2026-12-08
member: 彥勳
ai: Claude Code (Opus)
step: s8
status: 完成
branch: s8/彥勳-article-api
commit: 與這份紀錄同一個 commit
decisions: []
---

# 單篇新聞分析 API 加上框架內立場、整體偏離強度、框架外最突出的軸

## 這次做了什麼

- `steps/s8_analysis/yanxun/article_api.py` 的 `analyze()` 多回傳三項（使用者 12/8 在專案對話同意）：
  - 每個框架的 `stance`：前 5 條 |essence| 軸上 s_k = Σ e·z / Σ|e|，`percentile_among_frame`（與標籤有框架 k 的訓練文章比）、`reference_articles`、每條軸的 `term`（加總 = s_k）。
  - `intensity`：1,023 條軸 z 的均方根；`percentile`（全部訓練文章）、`percentile_among_top_frame`（標籤有最明顯框架的訓練文章）、`cap_topic`（呼叫時指定 CAP 主題才有）。
  - `standout_axes`：|z| 前 10 條軸，偏向的一端、前 3 個推動詞、`in_frames`（哪些框架的前 30 條 essence 軸含它）、`uncovered`。
- `analyze()` 多一個選填參數 `cap_topic`（代碼或 S3 中文名稱）；HTTP body、CLI `--cap-topic` 同步。原有欄位不變。
- 參考分布：`ArticleAnalyzer.reference` 第一次用時從分數矩陣重算訓練文章的 stance、intensity、標籤、CAP 主題，存 `output/s8/yanxun/reference/pooled.npz`。
- `cases.py`：`resources/cases.csv` 加 `cap_topic` 欄；輸出多 `standout.csv`，`articles.csv`、`scores.csv` 加欄；`docs/evaluation/case_results.md` 加第 3 節（立場與強度）、第 4 節（突出軸）。
- `docs/evaluation/single_article_method.md` 加第 7 到 10 節（公式、例子、參考分布），原第 7 節限制改為第 11 節。
- 測試 `tests/test_s8_article_api.py` 加 3 項（手算 stance、intensity 與三種百分位、快取重讀、cap_topic 解析；standout 的排序與 in_frames；沒有參考分布時的退化）。

## 結果與數字

- `python -m pytest -q`：257 passed。
- 參考分布核對：Cook 337 篇加我們 185,252 篇，bias 平均與 pooled 模型的 mu 差 0.0、標準差比 1.0；我們文章的 LLM 標籤與 `train_labels` 逐列相同。重算約 10 秒，快取 10MB。
- 訓練文章 intensity：中位數 0.95，5% 到 95% 為 0.65 到 1.38。各框架 stance 在全部訓練文章上的平均約 0。
- 個案 31 篇重跑（`--offline`），第 1、2 節與上一版完全相同。
- 例子 TVBS 美光（公平與平等）：stance +3.04（同框架 100%）、intensity 1.24（全部 87.9%、公平與平等 94.6%、勞動 91.7%）；最突出的兩條軸 勤懇｜荒疏、和談｜戰爭 都不在任何框架的前 30 條 essence 軸。
- 同志酒吧：TVBS 犯罪與懲罰 stance +2.73（96%）、三立 +1.22（53%）；三立公平與平等 +1.38（84%）。強度 TVBS 0.99（58%）、三立 0.83（28%）。
- 娛樂新聞（金馬獎入圍名單）intensity 1.50 到 1.61，贏過 98% 以上：名單文章的用詞和一般新聞差很多，強度不等於語氣激烈（已寫進方法文件第 8 節）。

## 決定與理由

- stance 固定用前 5 條軸（與個案的 `top_axes` 一致），不跟著 `top_axes` 參數變，數字才能跨呼叫比較。
- 參考分布直接重算訓練文章的 z（照 S8 chain_eval 的對齊：Cook 在前），不用 out-of-fold；essence 含訓練文章自己，影響可忽略，已在方法文件第 10 節說明。
- 找不到分數矩陣時只少百分位、加 warning，API 仍可用（例如只有模型檔的環境）。
- 個案的 `cap_topic` 由我依 S3 的 CAP 類別定義指定：金馬獎、演唱會 0；毒品論述、同志酒吧 12；普發現金 1；中聯油脂 4（食品安全歸農業）；保險業投資 15；美光罷工 5。可再討論。

## 細節

- 指令：`python -m steps.s8_analysis.yanxun.cases --offline`（Mac CPU 約 9 分鐘，大多是載入套件與 CKIP；斷詞有快取）。
- 常數在 `article_api.py` 開頭：`STANCE_AXES = 5`、`COVER_AXES = 30`、`STANDOUT_AXES = 10`、`STANDOUT_WORDS = 3`、`REF_VERSION = 1`（快取格式，算法改了要加一）。
- 參考分布讀的檔：`s5/s5_bias_v1.npy`、`s5_axes_v1.csv`、`s5_score_rows_v1.csv`、`s4/s4_frames_llm_v2.jsonl`、`s4/cook/bias.npy`、`axes.csv`、`s3/s3_topics_v1.jsonl`（只用兩模型一致的 cap_code）。

## 踩過的坑

- Cook 的 `axes.csv` 欄序要和模型的特徵軸對上，用 axis_id 對應而不是假設同順序（測試故意把 Cook 欄序反過來）。
- 本機 main 上的 `s8/彥勳-article-api` 有一個沒推的 commit `cb871d9`（frame axes v0 試驗，標 not adopted）；這次從 `origin/main` 開分支，沒有帶上它。

## 交接

- 下一步：S6 `predict()` 與 `ours` 模型完成後，參考分布改用正式模型重算（換 `--model`，快取會依指紋自動重算）。
- 交給誰／等誰：無。
- 需要誰先交什麼：無。

## 對規範文件的影響

無。

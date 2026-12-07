---
date: 2026-12-07
member: 彥勳
ai: Claude Code（Opus 5.5）
step: s8
status: 完成
branch: s8/彥勳-article-api
commit: 見分支最後一個 commit
decisions: []
---

# 單篇新聞分析 API：輸入一篇新聞，輸出框架判斷與 essence 解釋

## 這次做了什麼

- 新增 `steps/s8_analysis/yanxun/article_api.py`：`ArticleAnalyzer` 類別、命令列（`--text`、`--file`）與 FastAPI HTTP 服務（`--serve`）。
- 流程：CKIP 斷詞（S2 公開介面 `segment_cached`、`tidy_tokens`）→ news 的詞彙表與詞分數、語料平均算 1,023 條軸的 bias（S5 公開介面 `bias_intensity`）→ S6 模型檔 `output/s6/models/pooled.npz` 的 `mu`、`sd`、`weights`、`cutoff` 算 14 個框架分數與有無 → 每個框架依 |essence| 取前 N 條軸解釋。
- 新增 `tests/test_s8_article_api.py`（4 項：分數與手算相同、解釋依 essence 排序與方向、沒有詞彙表內的詞會報錯、HTTP 端點）。
- `requirements.txt` 加 `fastapi`、`uvicorn`、`httpx`；`steps/s8_analysis/yanxun/README.md` 加用法。

## 結果與數字

- **與管線一致**：從 `output/s2/segment/articles.jsonl.gz` 取 5 篇（中央社 2 篇、ETtoday、公視、TVBS）的詞重算，bias 與 `output/s5/score/bias.npy` 對應列最大差 7.5e-9；框架分數與直接把模型套在該列上相同（差異只來自回傳時四捨五入到小數 4 位）。
- **從原文斷詞**：公視 `pts_b8dfe83320`（405 字）用 Mac CPU 跑 CKIP bert-base，193 個詞與 S2 存的詞完全相同；判斷 Security_and_defense、Public_opinion、Capacity_and_resources，與上面相同。
- **速度**：載入 0.1 秒（詞分數 660MB 用 mmap，只讀文章用到的列）；給詞時每篇 60 到 100 毫秒；從原文第一篇 6.8 秒（載入 CKIP），之後同一篇 0.05 秒（快取）。
- **HTTP**：`/health`、`/frames`、`/analyze` 試跑正常；一篇自擬的基本工資新聞判出 6 個框架（Economic、Fairness、Policy、Capacity、Quality_of_life、Legality）。
- `python -m pytest -q`：247 項通過。

## 決定與理由

- **模型預設 `pooled`**：本機只有 S6 原型的 `pooled`（Cook 人工標籤加 185,252 篇 LLM 標籤）與 `cook_coders`，論證鏈評估也用 `pooled`。Plan D 的 `ours` 模型檔放到 `output/s6/models/` 或 `output/news/s6/models/` 後可用 `--model ours`（或環境變數 `NBD_S6_MODEL`）。
- **解釋只用 essence**（12/6 會議）：每條軸回傳框架偏向的一端（`toward`、`essence`）、這篇的標準分數（`article_z`）、是否同向（`agrees`），以及這篇裡把分數往框架那一端推最多的詞（`push` = f(w)(s(w,a) - mu_a)/n）。`agreement` 是前 N 條軸中同向的比例（以 |essence| 加權）。權重不回傳，只用來判斷有無；回傳的 `note` 寫明 essence 描述框架、不是模型判斷這篇的依據。
- **不限制每篇最多 3 個框架**：S6 原型沒有上限，API 照模型門檻回傳；`common.frames.MAX_FRAMES_PER_ARTICLE = 3` 是標注規則。要不要在展示時只顯示前 3 個（依 `margin` 排序，已經排好）由使用的人決定。
- **直接讀 S6 模型檔**：S6 的 `predict()` 仍是 `NotImplementedError`，只讀檔案、不 import S6 內部模組（`test_steps_only_use_public_api` 通過）。`predict()` 完成後改用公開介面。
- **沒做的**：主題（S3 要本機 LLM 服務）、文字清理（S2 clean 會把媒體名換成占位詞；直接貼原文時媒體名可能留在詞裡，影響很小但存在）。

## 細節

- 檔案找法：`NBD_DATA`（沒設定是 `output/`）底下的 `s5/...`、`s6/...`，或 `news/s5/...`（Plan D 版面）。
- 回傳 JSON：`model`、`tokens`（詞數、詞彙表內詞數）、`pred_frames`、`frames`（14 個，有框架的在前，依 `margin` = 分數 - 門檻排序；每個有 `score`、`cutoff`、`percentile`（高於多少比例訓練文章的 out-of-fold 分數）、`percentile_among_frame`、`base_rate`、`explanation`）、`warnings`（詞彙表內的詞少於 30 個時提醒分數不穩）。
- 本機環境：repo 下的 `.venv`（uv，Python 3.11，已在 `.gitignore`），`uv pip install -r requirements.txt`。

## 踩過的坑

- Hugging Face 下載 CKIP 模型卡在 0 位元組（xet 下載）：設 `HF_HUB_DISABLE_XET=1` 後正常，約 3 分鐘 390MB。
- FastAPI 的請求模型定義在函式裡，加上檔案的 `from __future__ import annotations`，型別變成字串解析不到，`/analyze` 回 422；改成把真正的型別放進 `__annotations__`。
- `segmentation.device: 0` 在 Mac 上沒有 CUDA，改為自動判斷（沒有 CUDA 就用 CPU），也可 `--device -1`。

## 交接

- 下一步：可以拿它做個案展示（貼一篇新聞看框架與軸）；`/frames` 可給前端畫每個框架的說明。
- @棨翔：單篇新聞展示網頁若要用，可呼叫 `POST /analyze`；S6 `predict()` 完成或 `ours` 模型檔上傳後告訴我，改用公開介面與正式模型。
- 需要誰先交什麼：無。

## 對規範文件的影響

- 無。

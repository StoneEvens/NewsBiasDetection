# S8：彥勳的論證鏈評估與媒體比較

| 項目 | 內容 |
|---|---|
| 負責人 | 彥勳（S8 統籌） |
| 輸入 | `output/` 的 2026-12-03 共用資料包、`output/s6/`（S6 原型：pooled 與 cook_coders 模型）、`output/e5/` |
| 輸出 | `output/s8/yanxun/` |
| 說明與結果 | `docs/evaluation/logic_chain.md`；S6 更新後的新數字 `docs/evaluation/s6_refresh_2026-12-17.md` |

框架判斷從哪來由 `s6_source.py` 決定（2026-12-17）：`--scope heldout`（預設，S6 交付的 valid + test 判斷，`--s6 output/s6_no_topic`）、
`--scope full`（`ours` 全期）、`--scope prototype --s6 output/s6-deprecated`（12/6 原型）。

```bash
python -m steps.s8_analysis.yanxun.chain_eval          # 幾秒；不需要分數矩陣
python -m steps.s8_analysis.yanxun.within_frame_axes   # 需要 s5_bias_v1.npy，約 2GB 記憶體
python -m steps.s8_analysis.yanxun.gap_checks          # 約 10 秒；不需要大檔案
python -m steps.s8_analysis.yanxun.local_checks        # 需要 s2_articles_v2.jsonl 與 s5_bias_v1.npy，約 3GB 記憶體
python -m steps.s8_analysis.yanxun.lean_analysis       # 藍綠分組（square.news）與框架、軸、議題；約 2 分鐘
python -m steps.s8_analysis.yanxun.article_api --file 新聞.txt --title-first-line   # 單篇新聞分析，印出 JSON
python -m steps.s8_analysis.yanxun.article_api --serve --port 8000                  # 單篇新聞分析 HTTP API
python -m steps.s8_analysis.yanxun.cases                                            # 個案展示：resources/cases.csv 的 31 篇
```

### 單篇新聞分析 API（`article_api.py`）

輸入一篇新聞（原文，或已斷好的詞），輸出 1,023 條軸的 microframe 分數算出的 14 個框架分數、有無（S6 門檻）、
在訓練文章中的百分位，以及每個框架依 |essence| 排序的前幾條軸：框架偏向的一端、這篇的標準分數、是否同向、
這篇裡把分數推向那一端最多的詞。另外三項（12/8 加）：每個框架的**框架內立場** `stance`（前 5 條 essence 軸上
Σ e·z / Σ|e|，與同框架訓練文章比的百分位）、**整體偏離強度** `intensity`（1,023 條軸 z 的均方根，與全部、最明顯框架、
指定 CAP 主題的訓練文章比）、**框架外最突出的軸** `standout_axes`（|z| 前 10 條，標出不在任何框架前 30 條 essence 軸的軸）。

- HTTP：`POST /analyze`，body `{"text": "...", "title": "...", "top_axes": 10, "top_words": 5, "cap_topic": "12"}`（或 `"tokens": [...]` 不斷詞）；
  `GET /frames` 每個框架的 essence 軸；`GET /health`。啟動後 `http://127.0.0.1:8000/docs` 有互動式文件。
- Python：`ArticleAnalyzer().analyze(text=...)`。
- 需要 `output/s5/embed/vocabulary.txt`、`output/s5/score/word_scores.npy`、`corpus_mean.npy`、`axes.csv`
  與 `output/s6/models/pooled.npz`、`.json`（`--model` 可換 `cook_coders`）。斷詞用 CKIP bert-base（Mac 用 CPU，
  第一篇約 7 秒載入模型，之後每篇約 0.1 秒加斷詞時間；斷詞結果快取在 `output/s8/yanxun/segment_cache/`）。
  HTTP 需要 `fastapi`、`uvicorn`（`requirements.txt`）。
- 百分位的參考分布第一次用時從 `s5_bias_v1.npy`、`s4/cook/bias.npy` 等重算（約 10 秒、1.5GB），
  存在 `output/s8/yanxun/reference/<模型>.npz`；缺檔時 stance、intensity 只少百分位，回傳加一條 warning。
- S6 的 `predict()` 還沒實作，這裡直接讀 S6 存下的模型檔；完成後改用公開介面。
- 每個數字怎麼算、怎麼讀：`docs/evaluation/single_article_method.md`。

### 個案展示（`cases.py`）

`resources/cases.csv` 是組內「News Collection」試算表整理的 8 個議題、31 篇（三立、聯合報、TVBS、中央社）。
全文從原網頁抓（新聞蒐集工具的 `twnews`），存在 `output/s8/yanxun/cases/`，不進 repo；結果整理成
`docs/evaluation/case_results.md`（只有標題與數字）。

- `chain_eval.py`：LLM 標籤與 Cook 人工標籤（環節 2）、E5 摘要（環節 4）、框架層級可解釋性：essence 與權重是否一致、兩種排序的前幾條軸（環節 5）、各媒體的框架比例與扣掉議題組成後的差異（環節 6）。
- `within_frame_axes.py`：同一議題、同一框架內，媒體在語意軸上的差異，並以打亂媒體標籤當對照（環節 7）。
- `lean_analysis.py`：依 square.news 的藍綠分組（`square_news_lean.csv`，D-029），在媒體層級拆解框架、議題、語意軸的差異，並找出藍綠之外解釋最多的分組；方法與結果見 `docs/evaluation/lean_analysis.md`。可用 `--pred-file` 換成 Plan D 的預測。
- `gap_checks.py`、`local_checks.py`：方法文件第 1 章尚未檢驗的項目（RQ3 多元性、結論穩定性、樣貌來源、無框架文章、主題字、轉載一致、文章長度），方法與結果見 `docs/evaluation/chapter1_gaps.md`。

只讀檔案，不 import 其他步驟的程式；預測框架用 pooled 模型的 out-of-fold 分數與 S6 的門檻，等 S6 的 `predict()` 完成後改用公開介面。E6 由建幃負責，這裡不計算。

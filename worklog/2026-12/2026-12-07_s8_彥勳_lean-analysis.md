---
date: 2026-12-07
member: 彥勳
ai: Claude Code（Opus 5.5）
step: s8
status: 完成
branch: s8/彥勳-lean-analysis（從 s8/彥勳-article-api 分出）
commit: 未 commit
decisions: [D-029_outlet-lean-square-news.md]
---

# 用 square.news 的藍綠分組比較 7 家媒體的框架、microframe、議題，並找出藍綠之外的差異

## 這次做了什麼

- 讀 square.news 研究方法頁（https://square.news/methodology ，2026-11-07 更新；頁面是 JS 渲染，用瀏覽器讀），
  把 7 家媒體的分數、認知比例存成 `steps/s8_analysis/yanxun/square_news_lean.csv`。
- 新增 `steps/s8_analysis/yanxun/lean_analysis.py`：媒體層級的變異拆解、105 種分法的排列對照、其他分組與最佳分法、
  框架的議題組成拆解、語意軸（原始、同議題內、同框架同議題內）、文章重抽樣。可用 `--pred-file` 換 Plan D 預測。
- 方法與結果：`docs/evaluation/lean_analysis.md`。決策 D-029。`yanxun/README.md` 加說明。

## 結果與數字

- 標籤：偏藍 中天 −0.72、TVBS −0.42；中間 ETtoday 新聞雲 −0.09、中央社 +0.08、公視 +0.20；偏綠 自由 +0.69、三立 +0.77。
- 藍綠組之間占媒體差異的比例（`lean_share`，隨機期望 0.333，105 種 2-3-2 分法的排名）：
  框架比例 0.378（35 名，重抽樣 95% 區間 0.364–0.395）；議題組成 0.326（41）；議題組成之外 0.427（32，0.400–0.451）；
  議題比例 0.298（45）；語意軸原始 0.286（55）、同議題內 0.249（63）、同框架同議題內 0.290（62）。2026 年只用 30,245 篇結果相同（0.256 到 0.436）。
- S4 LLM 標籤（`output/s8/yanxun/lean_llm/`）：框架 0.348（39 名）、議題之外 0.344（43 名）。
- 只看 4 家藍綠媒體：藍 vs 綠在 3 種 2 對 2 分法中，框架與議題排第 3，軸排第 2。
- 單一特徵：14 個框架沒有 `p_perm` ≤ 0.05；同議題內 1,023 條軸只有 10 條（2026 年 12 條）。
- 藍綠方向最一致的是語氣軸（`佳音|噩耗`、`和婉|粗暴`、`舒坦|鬱悶`、`泰然|驚駭`），藍營偏負面端，Spearman −0.75 到 −0.93，
  但只有 0.1 到 0.2 個標準差，且主要來自中天（全期 +0.22，2026 年 +0.09）。
- 藍綠之外：中央社＋公視 vs 其他五家的二分法解釋框架差異 0.739、議題 0.814，是 63 種二分法中最高；
  最佳 2-3-2 分法是 中央社＋公視 ／ 中天＋自由 ／ ETtoday＋三立＋TVBS（框架 0.839）。同組兩家的差常大於藍綠之差：
  ETtoday vs 公視 Policy 29.5 個百分點、自由 vs 三立 Capacity 14.5，藍減綠最大只有 Health 4.9。
- 議題組成之外占框架差異平方和 0.188（媒體等權重；`chain_eval.py` 以篇數加權是 0.19），與先前 81／19 一致。
- 只用 test（使用者問合理性後加 `--split test`，2026-05 到 10，18,311 篇，7 家各約 2,600 篇，輸出 `output/s8/yanxun/lean_test/`）：
  框架 0.345（41 名）、議題 0.239（60 名）、議題之外 0.382（37 名）、語意軸 0.28 到 0.31；中央社＋公視 vs 其他仍是最佳二分法（框架 0.689、議題 0.766）。
- 每篇最多 3 個框架（使用者問後加 `--max-frames 3`，依分數減門檻取前 3；輸出 `lean_top3/`、`lean_top3_test/`）：模型預測 25.8% 的文章超過 3 個框架；
  設上限後框架 0.389（36 名）、議題之外 0.445（30 名），只用 test 0.352（36 名），結論不變。
- **改以每篇前 3 個框架為主**（使用者看過框架最多的文章後決定）：`--max-frames` 預設改 3，依「分數減門檻」取前 3；0 為不限。
  理由：依超過門檻的幅度排序，與 LLM `frames_all` 一致的比例第 1 名 89%、第 2 名 72%、第 3 名 62%、第 4 名 52%、第 5 名 48%、第 6 名 42%；
  框架最多的一篇（ettoday_bc3d63494c，美國中止與緬甸貿易，10 個框架）尾端的 Morality、Crime、Public_opinion 只略過門檻。
  重跑後（`lean/`、`lean_test/`、`lean_llm/` 改用 `frames`；不設上限的放 `lean_nocap/`、`lean_nocap_test/`；刪掉暫時的 `lean_top3*/`）：
  框架 0.389（36 名，區間 0.375–0.407）、議題組成 0.326、議題之外 0.445（30 名）、議題 0.298、軸 0.249 到 0.286；test 框架 0.352（36 名）；
  LLM `frames` 0.377（34 名）。公共對商業二分法框架 0.719、議題 0.814。議題之外占框架平方和 0.227（不設上限 0.188）。使用者決定前 3 個只用在藍綠分析、這份分析內統一用前 3 個寫；`chain_eval.py` 的 81／19 屬於主流程媒體比較，不改。
  上面幾行（不設上限的數字）保留作對照。
- `python -m pytest -q`：247 passed。

## 決定與理由

- 分組用 square.news（使用者 12/7 確認，「因為他有根據」）。S2 `camp` 留作對照（框架 0.795，但它是 4 組，分母不同）。
- 分析單位是媒體、7 家等權重，不做文章層級檢定：只有 7 家，文章層級的 p 值把同一家媒體的文章當獨立樣本，沒有意義。
  沒選混合模型，因為 7 個群集估不出穩定的媒體層級變異。
- 排列對照用固定組大小（2、3、2）的 105 種分法，因為組間比例隨組數、組大小變；最小 p 1/105，檢定力低，報告寫明。
- 預設用全部切分：這是描述性應用，不調參數或門檻；分數是 out-of-fold。原型 pooled 的交叉驗證不分時間，所以用 test 重跑檢查，結論相同。
- 語意軸以全部文章的平均與標準差標準化（不用模型的 `mu`、`sd`），換 Plan D 不需要模型檔；同框架內的軸才需要 `essence`。

## 細節

- `python -m steps.s8_analysis.yanxun.lean_analysis`（約 1 分 50 秒，記憶體約 2GB；預設 `--periods all,2026 --reps 200 --n-axes 30`）。
- `python -m steps.s8_analysis.yanxun.lean_analysis --frames llm --bias none --out output/s8/yanxun/lean_llm`（約 45 秒）。
- 框架：S6 原型 `pooled` 的 out-of-fold `train_scores[337:]` 加 `cutoff`，185,252 篇（中天 4,336）。議題只用兩模型一致的 `cap_code`。
- 輸出 `output/s8/yanxun/lean/<期間>/`：`decomposition.csv`、`features_<量>.csv`、`outlet_values_<量>.csv`、
  `best_partitions.csv`、`pair_gaps.csv`、`features_within_frame.csv`；`lean/summary.json`、`decomposition_all_periods.csv`。

## 踩過的坑

- square.news 的頁面用一般抓取只拿到標題（JS 渲染），改用瀏覽器讀表格。
- 協調訊息說 square.news 量的是「讀者的藍綠傾向」，實際是「受訪者對媒體立場的印象」，文件已更正。
- 中天的媒體類型在蒐集程式是 `online`、S2 是 `tv`；這裡的「電視對非電視」分組照 S2，結果不影響結論（0.08 到 0.29）。

## 交接

- ETtoday 的 ettoday_bc3d63494c 網址日期是 2026-01-01，資料的 `month` 是 2021-03，發布日期可能有誤，請棨翔確認蒐集程式的 ETtoday 日期來源。
- 下一步：Plan D 預測出來後用 `--pred-file` 重跑；報告第 8 節可引用 `docs/evaluation/lean_analysis.md` 第 3.4 節的寫法。
- 交給誰／等誰：棨翔的 Plan D 預測檔（`article_id` 加 `pred_frames`）。
- 需要誰先交什麼：無其他。

## 對規範文件的影響

- 《研究方法定稿》第 8 節（RQ2 媒體比較）：若報告藍綠，建議加一段「藍綠分組來自 square.news 認知調查（D-029），
  分析單位是媒體，以 105 種分法的排列對照判斷藍綠是否比隨機分組更能解釋差異」，並把「公共媒體與通訊社 vs 商業媒體」列為主要差異軸。

---
date: 2026-12-06
member: 彥勳
ai: Claude（Opus 5.5）
step: s8
status: 進行中
branch: s8/彥勳-logic-chain
commit: 未 commit
decisions: []
---

# 報告論證鏈的評估：標籤可信、框架層級可解釋性、媒體比較

## 這次做了什麼

- 開 `steps/s8_analysis/yanxun/`：`chain_eval.py`（論證鏈上可以用程式跑的環節）、`within_frame_axes.py`（同框架同議題的媒體軸差異，需要 `s5_bias_v1.npy`）、`README.md`。`steps/s8_analysis/README.md` 加一行指向這裡。
- 結果寫在 `docs/evaluation/logic_chain.md`；輸出檔在 `output/s8/yanxun/`。
- 評估對象是 `output/s6/` 的 S6 原型（pooled 與 cook_coders、today、1,023 軸），不是 Plan D 正式版本。E6 由建幃負責，只引用 S6 的 `evaluation.csv`。

## 結果與數字

- **標籤可信（Cook test 68 篇）**：LLM 投票對最終標籤 F1 0.729、對兩位標注者 0.688／0.681；標注者彼此 0.671。弱的是 Morality（0.43，人彼此 0.91，是 LLM 的弱點）、Quality_of_life 0.48、Legality 0.52、Capacity 0.58、Fairness 0.59（後三者人也不一致）。
- **essence 與權重幾乎無關**：前 20 條軸重疊中位數 Cook 0 條、news 1 條；全部軸等級相關中位數 0.08、0.00；essence 前 20 條中權重方向相反的中位數 7、8.5 條。每個框架要 71 到 94 條軸才累積一半的正向貢獻，約一半的軸是負貢獻。
- **框架層級用 essence 排序**（與組員討論後決定）：essence 已通過 E5 的信度與區辨效度檢查，且不受軸之間共線性影響；權重因共線性不能逐條解讀。news 模型 essence 前 5 條軸：8 個框架與 codebook 對得上（Crime、Legality、Political、Security、External、Economic、Cultural、Policy），5 個部分對得上，Fairness 對不上；貢獻排序只有 5 個對得上。貢獻排序保留在 `c_frame_axes.csv` 供參考。
- **媒體比較（185,252 篇，pooled out-of-fold 分數）**：模型與 LLM 標籤的媒體差異相關 0.963；整體框架比例等於標籤比例（門檻規則決定，差 < 0.04 個百分點）。中央社、公視偏 Policy 與 Capacity，三立、TVBS、東森偏 Public_opinion；媒體差異平方和 81% 來自議題組成、19% 在議題組成之外（直接標準化，130,678 篇、20 個議題）。中天只有 4,336 篇。
- **框架之外的差異（`within_frame_axes.py`，依 |essence| 選每個框架前 30 條軸）**：56 個「議題 x 框架」格子全部高於隨機打亂（實際最大 eta 平方中位數 0.076，隨機 0.011，8.1 倍；41 格超過 5 倍）；最高與最低媒體差中位數 0.54 個標準差。45 格的最高或最低是中央社，`人民|政府` 在 11 格的前 30 條軸裡都是中央社最偏「政府」端，可能是通訊社文體，與切入角度分不開。改用貢獻排序選軸結果幾乎相同（0.073、7.4 倍、49 格涉及中央社）。
- 測試：`tests/test_contracts.py` 14 項通過（跨步驟 import 檢查）。

- **第 1 章缺口（`gap_checks.py`，結果與方法見 `docs/evaluation/chapter1_gaps.md`）**：RQ3 各議題有效框架數 5.6（健康）到 11.6（移民），同議題媒體框架組成 JSD 最大 0.053；媒體差異 55 格（≥ 2 個百分點）重抽樣全部穩定，門檻 x0.8 到 x1.2 相關 ≥ 0.997、0 格翻轉；Crime、Cultural、Health、Political、Security 的文章集中在單一議題，沒有框架被單一媒體主導（最大 30%）；無政策議題文章模型每篇 1.22 個框架、LLM 1.29，約四分之三仍有框架，對錯待人工；Cook 上控制主題後 14 個框架樣貌方向都維持，Economic、Quality_of_life 約兩成來自主題。`local_checks.py`：轉載配對 474 對，模型框架 Jaccard 0.97（LLM 0.81），隨機配對 0.30；模型對長度比 LLM 不敏感（每篇框架數模型 2.1 到 2.7、LLM 1.7 到 3.1，短文多判、長文少判，各媒體平均 563 到 688 字，影響小）；news 控制主題後樣貌方向全部維持（相關中位數 0.92），但 Policy、Security、External 等約一半強度和議題有關。

## 決定與理由

- 預測框架用 pooled 的 `train_scores`（out-of-fold），不用 in-sample 分數，也不等 `predict()`；`predict()` 完成後改用公開介面。
- 議題只用兩模型一致的 CAP 主題（`cap_code` 非空），避免把主題分歧帶進媒體比較。
- 框架層級的解釋維持 essence 排序（S6 的 `frame_essence_top20.csv`、E5 盲評）。寫法限定為「有框架的文章平均長什麼樣」，不說成模型的判斷依據；判斷依據交給 E6b。

## 細節

- `python -m steps.s8_analysis.yanxun.chain_eval`（約 4 秒）；`python -m steps.s8_analysis.yanxun.within_frame_axes`（讀 `s5_bias_v1.npy`，約 2GB 記憶體）。
- pooled 模型前 337 列是 Cook，之後的 185,252 列對應 `s5_score_rows_v1.csv` 中有 `frames_all` 的文章（已逐篇核對標籤相同）。
- 直接標準化只用篇數至少 200 的議題；同議題比較取最大的 6 個議題（不含無政策議題）、每格至少 100 篇。

## 踩過的坑

- 先前在討論中說設計 A「接近單一人工標注者（各標注者對最終標籤 0.57 到 0.60）」說錯了：`coders.csv` 的 `f1_coder1`、`f1_coder2` 是模型對各標注者，不是標注者對最終標籤。正確說法：模型對兩位標注者 0.599、0.567，略低於標注者彼此的 0.671。

## 交接

- @建幃 E6b：判斷依據分散（71 到 94 條軸才累積一半正向貢獻，約一半的軸負貢獻），文章層級「前幾條關鍵軸」的解釋需要忠實度檢查。E5 的 Top-5 盲評維持 essence 排序。
- @棨翔 S6：`frame_essence_top20.csv` 維持 essence 排序，不需改；Windows 上 `tests/test_s5_deliver.py::test_load_words` 因 mmap 開著的檔案不能覆寫而失敗，第二次 `np.save` 前加 `del w` 可修。
- `within_frame_axes.py` 加 `--ranking`，預設改為 |essence| 選軸（與框架樣貌表一致），已重跑並更新 `logic_chain.md` 第 6 節。
- 下一步：可考慮排除中央社重跑 `within_frame_axes.py`，看其他媒體之間是否仍有差異。

## 對規範文件的影響

- 《研究方法定稿》第 6 節「top-k 語意軸怎麼取」：建議定為依 |essence| 排序，並寫明這是框架樣貌的描述、不是模型的判斷依據，理由見 `docs/evaluation/logic_chain.md` 第 4 節。
- 第 8 節 RQ2 比較方式：建議寫明只比較媒體之間的相對差異，並區分議題組成與議題組成之外的差異。

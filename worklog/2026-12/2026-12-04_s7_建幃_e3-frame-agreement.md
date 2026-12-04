---
date: 2026-12-04
member: 建幃
ai: Codex
step: s7
status: 完成
branch: EVAL
commit: a621762（本次未 commit）
decisions: [D-022_s4-contract-frames.md, D-029_e3-frame-agreement.md]
---

# 實作 E3 雙模型框架一致性並以 S4 原始強度執行

## 這次做了什麼

- E3 支援讀 S4 交付 JSONL 的 `votes`，或讀同批原始 `labels_ours.csv`，計算整體與 14 個逐框架 nominal Krippendorff’s α。
- S4 交付檔 `s4_frames_llm_v2.jsonl` 未在本機找到。實跑使用資料包中的原始強度，依 `doc_id` 對齊 GPT-OSS-20B 與 Gemma 4 31B IT，結果說明檔記錄來源路徑與 SHA-256。

## 結果與數字

- 185,257 篇中，185,252 篇有完整雙模型標註，與 S4 交付紀錄篇數一致。5 篇缺完整標註。合併 2,593,528 對文章與框架判斷後，α 為 0.655963，二元判斷一致率 88.84%，兩模型整組框架完全相同的文章占 23.89%。
- 逐框架最高為 Political 0.812917、Crime and punishment 0.808323，最低為 Morality 0.419471、Capacity and resources 0.440737。
- 存在 `output/s7/s7_e3_result_v1.json`、`output/s7/s7_e3_metrics_v1.jsonl`、`output/s7/runs/20261204_144441_737990_E3.csv` 及各自說明檔。15 列指標全部通過 `s7_metrics` 契約檢查。
- S7 原生回歸測試 21 項通過，包括 JSONL 與直接輸出路徑的測試。全庫 pytest 因本機套件缺少可用的 `pytest.__main__` 未能啟動。

## 決定與理由

- 用 `present_at: 2` 把各模型原始強度獨立轉為二元框架標註，沿用 S4 的存在定義。整體 α 依所有文章與框架的配對計算，逐框架 α 分別估計。

## 細節

- 執行 `python -m steps.s7_eval.run E3 --input ../../nbd_data/nbd_data/s4/llm_labels/labels_ours.csv --output-dir output/s7`。
- 契約檢查 `python -m common.check s7_metrics output/s7/s7_e3_metrics_v1.jsonl`。

## 交接

- 結果留在本機供人工上傳。若取得 S4 交付 JSONL，可改指到該檔再跑並逐項核對。襄茗可確認 E3 整體 α 的合併定義。人工標籤比較另行執行。

## 對規範文件的影響

- 研究方法第 7 節 E3 可補記二元化規則、整體 α 的合併單位、逐框架 α 與缺標處理，待確認後寫回。

## 2026-12-04 使用正式 S4 交付檔重跑

- 執行 `python -m steps.s7_eval.run E3 --input ../../nbd_data/nbd_data/s4/s4_frames_llm_v2.jsonl --output-dir output/s7`，產出 `s7_e3_result_v2.json`、`s7_e3_metrics_v2.jsonl` 和 `runs/20261204_150824_170253_E3.csv`，各附同名說明檔。
- v2 輸入 185,252 篇，全部有完整雙模型強度。v1 原始 CSV 的 185,257 篇中有 5 篇因缺標被排除，兩次均使用 185,252 篇有效配對。v2 模型欄位為交付檔的 `gemma`、`gpt`。
- 整體 α、14 個逐框架 α、各框架的二元配對計數及完整框架集合一致率與 v1 完全一致。JSONL 和單次 CSV 與各自的 v1 逐位元組相同。v2 的 15 列指標通過契約檢查。

---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: s4
status: 進行中
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-008_accept-llm-labels.md, D-011_share-cutoff.md, D-017_contract-fields-s3-s4.md]
---

# S4 原型交接：語言模型框架標籤與 Cook 標注資料集

## 這次做了什麼

- 原型的 llm_labels（8-1）與 cook（6）搬到 `steps/s4_frames/`。

## 結果與數字

- 9,850 篇我們的文章有標籤；Cook 274 篇（57 篇 test）。輸出與原型相同。
- Cook 上的基準（對 final labels）：qwen AUC 0.846、F1 0.600；gemma 0.861、0.638；投票 0.880、0.677；兩位標注者彼此 F1 0.652。

## 決定與理由

- 兩個模型都不開 thinking（開 thinking F1 0.692 對 0.678，但每 1,000 篇要約 13 小時）。另外試過 4 個模型，沒有幫助，答案留在快取。
- 投票：兩個模型的強度相加，與每個框架的 cut-off 比；cut-off 用 share（D-011）。F1 cut-off 保留為 `cutoff: f1`。
- 框架用名稱（D-005），與契約不同（D-017）。

## 細節

- 指令：`python -m steps.s4_frames.run cook`（要先跑 S5）、`python -m steps.s4_frames.run llm_labels [--limit N]`（要先跑 S3，需要 LM Studio）。
- codebook：`steps/s4_frames/resources/frames/frame_definitions.tsv`（Cook et al. Table 1 原文與中譯），prompt 只有 codebook。
- 答案快取在 `output/s4/llm_labels/cache/`；`labels_ours.csv` 決定已標過的文章（抽樣先選它們），不要刪。
- Cook 全文：`tools/cook_collection/fetch_framing_dataset.py` 抓到 `data/cook_collection/framing_articles.sqlite`（不進 repo）。
- 公開介面：`run_llm_labels`、`run_cook`、`coder_labels`，以及原指示的 `load_frames_llm()`、`load_gold()`（讀交付檔，尚未產生）。

## 踩過的坑

- 只靠快取重跑時少了 `labels_ours.csv` 會抽到別的文章（見 all 的紀錄）。

## 交接

- 下一步：襄茗接手 S4a 時沿用這套模型與 codebook，或在同一套快取上換 prompt；人工抽查：`output/s4/llm_labels/check_sample.csv`。
- 交給誰／等誰：襄茗
- 需要誰先交什麼：彥勳決定契約欄位（D-017）

## 對規範文件的影響

- 協作規範第 3 節 s4_frames_llm：框架用名稱（D-005、D-017）。

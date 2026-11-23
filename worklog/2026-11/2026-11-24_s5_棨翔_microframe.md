---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: s5
status: 完成
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-009_s5-storage-format.md, D-012_axis-sets.md]
---

# S5 microframe：1,023 條語意軸，每篇文章的 bias 與 intensity

## 這次做了什麼

- 原型的 vocab、axes、embed（4）與 score（5）搬到 `steps/s5_microframe/`；軸準備工具搬到 `tools/`。

## 結果與數字

- 詞彙 42,150 詞；向量 Qwen3-Embedding-4B（bfloat16）。
- 1,023 條軸（`axes_zh_v2.csv`），12,424 篇文章有分數（120 篇沒有可用的詞被略過）。
- 與原型相同（浮點差 1e-8）。

## 決定與理由

- 儲存格式沿用原型（D-009）。
- 軸集合：A 用 113 條暫定框架集、B 用 top 1,000（D-012）。

## 細節

- 指令：`python -m steps.s5_microframe.run embed`（需要 GPU）、`... run score`。
- 向量快取：`output/s5/embed/vectors/`。
- 軸準備：`python tools/axis_preparation/prepare_axes.py embed | select | confirm --from F | write --sets`；人工決定寫在 `steps/s5_microframe/resources/axes/axis_decisions.csv`，重跑會保留。
- 公開介面：`load_axes`、`pole_words`、`load_vectors`、`bias_intensity`、`read_word_list`、`word_filter`；`load_scores()` 尚未實作。

## 踩過的坑

- 45 條軸是詞與它的否定（民主對不民主），其中 34 條的否定端會吸引所有 不、非、無 開頭的詞；軸準備工具的審閱處理了這類。

## 交接

- 下一步：和組員一起填 `data/axis_preparation/review_sets.csv` 的 decision 欄（frame、description、drop），再 `confirm`、`write --sets`；實作 `load_scores()`。
- 交給誰／等誰：棨翔
- 需要誰先交什麼：無

## 對規範文件的影響

- 協作規範 S5：補上儲存格式（D-009）。

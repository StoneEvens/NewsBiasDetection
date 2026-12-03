---
id: D-026
title: S5 交付檔加上詞層級的 s5_vocabulary 與 s5_word_scores
status: 已定案
date: 2026-12-04
decided_by: 棨翔（S5、S6 負責人）
steps: [s5, s6]
---

# D-026 S5 交付檔加上詞層級的 s5_vocabulary 與 s5_word_scores

## 背景

S6 要列出推動每條軸的詞（`frame_words.csv`、`profile_check.csv`），原型直接讀 S5 的工作檔 `vocabulary.txt`、`word_scores.npy`、`doc_term.npz`。D-023 的交付檔沒有這些，所以 S6 不能只靠交付檔跑。

## 決定

1. 新增 `s5_vocabulary_v<N>.txt`（UTF-8，一行一詞，順序即 `s5_word_scores` 的列）與 `s5_word_scores_v<N>.npy`（詞 × 軸 s(w, a)，float32，欄順序同 `s5_axes`），各有說明檔。讀取用 `steps.s5_microframe.load_words()`。
2. 文章的詞數不交付：S6 由 `s2_articles` 的 `tokens` 與詞彙重建（`doc_term.npz` 不再讀）。
3. 士瑋的全量 S5 要補這兩個檔（重跑 `python -m steps.s5_microframe.run deliver`，升版本）。

## 影響

- 程式：`steps/s5_microframe/{deliver.py, __init__.py}`、`common/contracts.py`（`s5_axes` 的說明）、`steps/s6_frame_model/frames.py`。
- 下游步驟：S6。
- 文件：協作規範 S5 節（待更新）。

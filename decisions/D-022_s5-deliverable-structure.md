---
id: D-022
title: S5 交付檔的資料結構：語意軸定義 CSV，文章分數為 NumPy 矩陣加索引檔
status: 提議
date: 2026-12-01
decided_by: 棨翔（S5 負責人）待確認；士瑋依《交付協議》S5 節提出並先做出交付檔
steps: [s5, s6, s7, s8]
---

# D-022 S5 交付檔的資料結構：語意軸定義 CSV，文章分數為 NumPy 矩陣加索引檔

延伸 D-009（矩陣格式），補上協作規範 S5 節要求的欄位、索引與版本。

## 背景

協作規範（交付協議）S5 節：語意軸定義（`axis_id`、`pole_neg`、`pole_pos`、`source`、`included`）可用 CSV；文章分數概念上為 `article_id × axis_id × feature → value`，大型數值資料不用 CSV、要能局部讀取、矩陣要附索引檔；數值計算用 float64，存檔精度由負責人決定；要產出 `axes_version`。待定案：儲存格式、計算範圍、軸表改版、高相關軸。原型（D-009）的矩陣以網址（`doc_id`）為列索引，沒有 `source`、`included`、`axes_version`，`load_scores()` 未實作。

## 選項

| 項目 | 選項 | 選了 |
|---|---|---|
| 儲存格式 | NumPy 矩陣加索引、Parquet 長表（約 3.8 億列）、Parquet 寬表 | NumPy 矩陣加索引（S6 已在用；mmap 可只讀部分列欄） |
| 軸表範圍 | 只列實際計分的 1,023 條；或連被篩掉的約 6,500 條候選（`included=false`）一起列 | 只列實際計分的（`included` 全為 true）；篩選紀錄日後可補列，不影響分數 |
| `axis_id` | 沿用文字 ID（例如 `戒嚴|解嚴`）；改整數 | 沿用文字 ID |

## 決定（提議）

1. `s5_axes_v<版本>.csv`（語意軸定義，順序即分數矩陣的欄順序）：`axis_id`、`pole_neg`（軸檔 `left`）、`pole_pos`（軸檔 `right`；bias 為正 = 偏向 `pole_pos`）、`source`（`moe_antonyms` 教育部反義詞候選、`frameaxis_wordnet` FrameAxis 的 WordNet 反義詞中譯，或兩者以 `;` 分隔）、`included`（全為 true），另加 `label_neg`、`label_pos`、`in_frame_set`（S6 設計 A）、`in_top1000`（S6 設計 B）、`axes_version`。
2. `s5_bias_v<版本>.npy`、`s5_intensity_v<版本>.npy`：文章 × 軸，float32 存檔（計算用 float64），列順序同 `s5_score_rows_v<版本>.csv`（`row`、`article_id`、`outlet`、`month`、`split`），欄順序同 `s5_axes`。
3. `axes_version`：軸檔名稱加 MD5 前 8 碼（目前 `axes_zh_v2-eaddb39a`），寫在 `s5_axes` 與說明檔；S6 記錄它。
4. 計算範圍：S5 有分數的全部文章（`in_scope` 全為 true，D-019）；詞彙少於 `vocabulary.min_words_per_article` 或沒有正文的文章沒有分數。
5. 軸表改版：全部重算（`score` 約 1.3 分鐘），升交付版本。
6. 高相關軸：沿用軸準備工具（|r| > 0.8 合併，D-012），被合併、剔除的軸不列在交付檔。
7. 讀取：`steps.s5_microframe.load_scores(article_ids, axis_ids, feature, axes_version)`，只讀需要的列與欄，回傳 dict（`article_ids`、`axis_ids`、`axes_version`、`bias`、`intensity`）。
8. 每個交付檔旁有同名 `.md` 說明檔。

## 影響

- 程式：`steps/s5_microframe/deliver.py`（新增）、`__init__.py`（實作 `load_scores`、匯出 `run_deliver`）、`run.py`（`deliver`；預設仍是 `embed`、`score`）、`score.py`（詞 × 軸分數改用 float64 計算，`word_scores.npy` 仍存 float32）；`common/check.py`（CSV 的值轉成布林、數字、null 後再檢查型別）。
- 下游步驟：S6 可改用 `load_scores()`（原型直接讀 `output/s5/score/` 仍可用）；S7 的 E4。
- 文件：協作規範 S5 節的待定案問題（儲存格式、計算範圍、軸表改版、高相關軸），待更新（由彥勳寫回）。

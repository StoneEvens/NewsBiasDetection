---
date: 2026-12-01
member: 士瑋
ai: Claude Code (Opus)
step: s5
status: 完成
branch: s5/士瑋-deliver
commit: 未 commit
decisions: [D-023_s5-deliverable-structure.md, D-009_s5-storage-format.md, D-012_axis-sets.md]
---

# S5 依交付協議產出交付檔 v1：1,023 條軸、185,257 篇，矩陣加索引（D-023 提議，待棨翔確認）

## 這次做了什麼

- 依《交付協議》S5 節定下交付檔結構（D-023），新增 `steps/s5_microframe/deliver.py` 與 `load_scores()` 的實作。
- `score.py`：詞 × 軸分數改用 float64 計算（`word_axis_scores`），存檔仍是 float32；文章的 bias、intensity 原本每個區塊就以 float64 計算。
- `common/check.py`：CSV 讀進來會轉型（布林、數字、null），否則有布林欄位的 CSV 契約（`s5_axes`）在命令列一定過不了。
- 新增 `tests/test_s5_deliver.py`。

## 結果與數字

- 語料：s2_articles_v2 的 186,327 篇；S5 有分數的 185,257 篇（1,070 篇詞彙少於 30 個，未計分）。詞彙 161,445 個。嵌入模型 Qwen3-Embedding-4B（bfloat16），軸檔 `axes_zh_v2.csv`（1,023 條）。
- 交付檔（`output/s5/`）：
  - `s5_axes_v1.csv`：1,023 列；`source`：moe_antonyms 956、frameaxis_wordnet 40、兩者 27；`in_frame_set` 113、`in_top1000` 1,000；`axes_version` = `axes_zh_v2-eaddb39a`。
  - `s5_bias_v1.npy`、`s5_intensity_v1.npy`：185,257 × 1,023，float32，各 758 MB。
  - `s5_score_rows_v1.csv`：185,257 列（`row`、`article_id`、`outlet`、`month`、`split`）。
  - 每個檔都有同名 `.md`。
- 檢查：`python -m common.check s5_axes output/s5/s5_axes_v1.csv` 全部通過；交付程式內檢查矩陣大小與列、欄索引一致、所有計分文章都在 s2_articles。`load_scores(axis_ids=["戒嚴|解嚴", "和平|猛烈"], feature="bias")` 回傳 185,257 × 2。
- 重跑 `score`（float64）1.3 分鐘：bias 跨文章標準差中位數 0.0129、intensity 中位數 0.0035，與先前相同。
- 測試：`python -m pytest -q` 191 passed。
- 評估節點 E4：`s7_eval` 尚未接上，沒跑。

## 決定與理由

- 見 D-023。矩陣加索引：S6 原型已用；mmap 可只讀部分列欄，符合「局部讀取」；Parquet 長表約 3.8 億列，太大。
- 軸表只列實際計分的 1,023 條（`included` 全為 true）。被篩掉的約 6,500 條候選需要軸準備工具的中間結果（`data/axis_preparation/`，在棨翔的機器），日後可補列，不影響分數。
- `axis_id` 沿用文字 ID：原型與 S6 已在用，可讀。
- `source` 由檔案推得：軸的任一組極點詞在教育部候選（`candidates_zh_tw.xlsx` 的 `moe_axes_deduplicated`）→ `moe_antonyms`；與舊的 168 條（`axes_zh.csv`）同 ID 或同首個極點詞 → `frameaxis_wordnet`。1,023 條都找得到來源。
- 嵌入模型維持 Qwen3-Embedding-4B：2026-11-25 在同一語料上與 EmbeddingGemma 2 比較，Qwen 的極點相似度中位數 0.62（Gemma 0.84）、能區分媒體的軸（媒體 eta² > 0.05）246 條（Gemma 117 條），Gemma 的軸端詞多為同字形而非同義。

## 細節

- 本機設定 `config.s5_qwen.yaml`（不 commit）：`output_dir: output_qwen`、`embedding.model` 指向本機的 Qwen3-Embedding-4B 資料夾。指令：`python -m steps.s5_microframe.run score deliver --config config.s5_qwen.yaml`。`embed` 在 2026-11-25 跑過（coffee，RTX 4090，4.6 分鐘）。
- 交付檔路徑由 `common.paths.data_path()` 決定（`output/s5/`，或 `NBD_DATA`），與 `output_dir` 無關。

## 踩過的坑

- `common.check` 讀 CSV 一律是字串，`included` 被判型別錯誤；已在 `common/check.py` 轉型。
- 第一次產生時只有 `s5_axes`、`s5_bias` 有說明檔；改成每個交付檔都寫。

## 交接

- 下一步：棨翔確認 D-023；S6 可改用 `load_scores()`，並記錄 `axes_version`。
- 交給誰／等誰：
  - 棨翔（S5 負責人）：確認 D-023；`STATUS.md` 的 s5 列由他更新；要不要補被篩掉的候選軸（`included=false`）。
  - 彥勳：協作規範 S5 節的待定案問題寫回。
  - 建幃：E4 接上 `load_scores()`。
- 需要誰先交什麼：無。

## 對規範文件的影響

- 《協作規範》S5 節：儲存格式（NumPy 矩陣加索引檔，檔名見 D-023）、計算範圍（全部有分數的文章）、軸表改版（全部重算並升版本）、高相關軸（軸準備工具合併，不列入交付檔）、`axes_version` 的格式。

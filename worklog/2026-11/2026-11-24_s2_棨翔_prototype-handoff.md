---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: s2
status: 進行中
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-016_split-rule-handoff.md]
---

# S2 原型交接：清理、CKIP 斷詞、交付檔（含暫定 split）

## 這次做了什麼

- 原型的 clean、segment 搬到 `steps/s2_preprocess/`。
- 新增 `deliver.py`：產生協作規範的 `s2_articles_v<版本>.jsonl`（`article_id`、`camp`、`medium`、`dup_group`、`split`）。

## 結果與數字

- 清理與斷詞輸出與原型逐筆相同（12,544 篇）。
- 交付檔 `output/s2/s2_articles_v1.jsonl`：12,463 篇，train 8,756、valid 1,881、test 1,826；18 篇屬於 dup_group；`python -m common.check s2_articles` 全部通過。
- 81 篇清理後全文為空（都是 udn，只剩標題），沒放進交付檔，寫在說明檔 `s2_articles_v1.md`。原型的 S5 本來就略過沒有可用詞的文章。
- E1（`python -m steps.s7_eval.run E1`）：dup_rate 0.0014；各家 1,568 篇，udn 1,487 篇。

## 決定與理由

- split 是暫定規則：70/15/15，以 dup_group 為單位，依 outlet × month 分層，seed 42（D-016）。
- dup_group：清理後全文去掉空白後完全相同者同一組。沒有做近似重複。
- `medium` 是暫定對照（`steps/s2_preprocess/resources/outlets.tsv`）：ltn、udn 報紙；setn、ctinews、pts、tvbs 電視；cna 通訊社；ettoday 網路。

## 細節

- 指令：`python -m steps.s2_preprocess.run`（清理與斷詞）、`python -m steps.s2_preprocess.run deliver`（交付檔，版本 `preprocess.deliver_version`）。
- 清理：媒體名稱換成 `outletname`，去掉署名與重複出現的模板段落（至少 12 個中文字、出現在至少 5 篇）；名單在 `steps/s2_preprocess/resources/cleaning/`。
- 斷詞：CKIP（`ckip-transformers`），結果快取在 `output/s2/segment/cache/`，同樣文字不會重斷。
- 公開介面：`load_articles()`（讀交付檔）、`article_id()`，以及給 S4 用的 `clean_articles`、`name_regex`、`normalize`、`read_patterns`、`ckip_input`、`segment_cached`、`tidy_tokens`。
- 規則與試驗：原型 `docs/plans/02_cleaning.md`、`03_segment.md`（`framing-analysis` 的 tag `prototype-2026-11-24`）。

## 踩過的坑

- 少數一次性的聲明仍留在全文（ETtoday 的評論免責聲明、報導中的專線句子），需要時加進清理名單。

## 交接

- 下一步：士瑋確認 split 規則、dup_group 定義與 `medium` 對照，然後產生 `s2_articles_v1.jsonl` 並跑 E1。
- 交給誰／等誰：士瑋
- 需要誰先交什麼：無

## 對規範文件的影響

- 協作規範第 3 節 s2_articles：欄位已符合；split、dup_group 的定義待士瑋寫回。

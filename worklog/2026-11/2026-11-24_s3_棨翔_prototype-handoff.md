---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: s3
status: 進行中
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-007_all-topics.md, D-017_contract-fields-s3-s4.md]
---

# S3 原型交接：本機語言模型給每篇文章一個主題

## 這次做了什麼

- 原型的 topics 搬到 `steps/s3_topics/`。

## 結果與數字

- `output/s3/topics.csv` 12,818 列（我們的文章與 Cook 的文章），與原型相同。
- 11/21 盲測：與第二次獨立標注一致約 82% 到 88%。弱點：society 被當成雜項、外國軍事被標成 defence_military、出現寺廟或教堂就標 religion。樣本：`output/s3/blind_sample_ours_compared.csv`。

## 決定與理由

- 全部主題（D-007）。主題清單是 AI 產生的 20 個細主題、12 個主題組（`steps/s3_topics/resources/topics/topics.tsv`，描述就是 prompt）。
- 輸出欄位與 `contracts.py` 的 s3_topics 不同（D-017），目前過不了契約檢查。

## 細節

- 指令：`python -m steps.s3_topics.run [--limit N]`；需要 LM Studio（設定在 `config.yaml` 的 `topics`）。
- 答案快取在 `output/s3/cache/`，換模型或改 prompt 才會重問。
- 公開介面：`run_topics`，以及給 S4 用的 `LMStudio`、`label_all`。
- 細節：原型 `docs/plans/07_topics.md`（`framing-analysis` 的 tag `prototype-2026-11-24`）。

## 踩過的坑

- 本機模型約 30 分鐘標 3,800 篇；文章更多時可用小分類器先標有把握的（試驗一致 95%）。

## 交接

- 下一步：依組員找到的主題 codebook 收緊 society、defence_military、religion 的描述後重標，再重跑 S6（混合 essence 會用到主題）。
- 交給誰／等誰：士瑋
- 需要誰先交什麼：彥勳決定契約欄位（D-017）

## 對規範文件的影響

- 方法定稿 S3：主題來源與範圍（D-007）。

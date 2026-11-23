---
date: 2026-11-24
member: 棨翔
ai: Claude (Opus)
step: all
status: 完成
branch: all/棨翔-pipeline
commit: 未 commit
decisions: [D-004_s1-sampling-collector-as-tool.md, D-005_frame-names.md, D-006_data-in-output.md, D-007_all-topics.md]
---

# 原型管線搬進 main 的新結構（依《repo 重整指示》並做了幾處調整）

## 這次做了什麼

- 依《repo 重整指示》建立 `AGENTS.md`、`CLAUDE.md`、`STATUS.md`、`worklog/`、`decisions/`、`common/`、`steps/s1` 到 `s8`、`docs/ai/`、`tests/test_contracts.py`、`.claude/skills/handoff/`。
- 原型（`framing-analysis` 的 tag `prototype-2026-11-24`，repo `NewsBiasDetectionProgram`）的最終版程式搬進各步驟資料夾；試驗用的程式與選項留在原型。
- 蒐集程式用 `git mv` 搬到 `tools/news_collection/`（不是指示裡的 `steps/s1_collect/`），S1 改為原型的取樣步驟（D-004）。
- resources 搬進用到它的步驟：`steps/<步驟>/resources/`。
- `python run.py <部分|all>` 依資料順序跑全部；`python -m steps.<步驟>.run` 只跑一步。

## 結果與數字

- `python -m pytest -q`：173 passed（原型 122、共用層 10、蒐集程式 41）。
- 重現檢查（VM 上，沿用原型的快取）：S1、S2 清理、S2 斷詞輸出與原型逐筆相同；S5 的 `doc_term.npz`、`axis_vectors.npy` 相同，`bias.npy`、`intensity.npy` 最大差 1.5e-8（CPU 浮點差）；S3 `topics.csv`、S4 `vote_ours.csv`、`vote_cook.csv`、`cutoffs.csv` 相同；S6 設計 A：AUC 0.864、micro-F1 0.653，與原型相同。
- 棨翔在 PC 上從 S1 跑完整個流程（`python run.py all`）：S6 的 `evaluation.csv`（90 列）、`coders.csv`、`random_axes.csv`、`learning_curve.csv` 與原型完全相同；k 相同（ours 15.604、cook_coders 16.241）。

## 決定與理由

- 與重整指示不同處，各開一份提議：S1 與蒐集工具（D-004）、框架用名稱（D-005）、資料放 `output/`（D-006）、全部主題（D-007）。
- 沒有把原型合併進 main：兩邊沒有共同歷史，合併會帶進所有試驗。改為只搬最終程式，原型保留在 `framing-analysis`。
- `common/contracts.py` 沒有改（S3、S4 的差異交給彥勳，D-017）。

## 細節

- 步驟輸出：`output/s1/`、`output/s2/clean/`、`output/s2/segment/`、`output/s3/`、`output/s4/cook/`、`output/s4/llm_labels/`、`output/s5/embed/`、`output/s5/score/`、`output/s6/`（`common/config.py` 的 `STEP_DIRS`）。工具的結果放 `data/`（`config.yaml` 的 `data_dir`），與流程的輸出分開。
- 執行順序依資料：load、clean、segment、embed、score、cook、topics、llm_labels、frames（S4 的 Cook 資料要 S5 的詞彙，S3 要 Cook 資料，S4 的標籤要 S3 的主題）。
- 跨步驟只 import 對方的 `__init__.py`：S4 用 S2 的清理與斷詞、S5 的計分處理 Cook 的文章；S4 用 S3 的 `LMStudio`、`label_all`；S6 用 S4 的 `coder_labels` 與 S5 的 `load_axes`、`load_vectors`。共用常數 `PLACEHOLDER` 搬到 `common/text.py`。
- 仍有跨步驟直接讀檔（例如 S6 讀 `output/s5/score/bias.npy`），改成 `load_*` 函式是後續工作。
- `tools/axis_preparation/axis_preparation.py`（軸準備工具）會 import S5、S6 的內部模組；工具不在 `steps/` 內，測試不檢查。
- Git：VM 上設了 `core.autocrlf true`（Windows 的工作目錄是 CRLF）。
- 資料檔整理到 `data/`（不進版控）：`data/news_collection/news.sqlite`（S1 讀）、`data/news_collection/exports/`（蒐集工具匯出的 34,744 篇）、`data/news_collection/html/`（1 月的原始 HTML）、`data/news_collection/pilot.sqlite` 與 `exports/pilot_*`（10 月試跑）、`data/cook_collection/`（Cook 全文）、`data/axis_preparation/`（軸準備工具）。蒐集工具的預設路徑也改到 `data/`：`--db data/news_collection/pilot.sqlite`、`--html-dir data/news_collection/html`、report 輸出到 `data/news_collection/exports/`；伺服器上若用新程式，記得把資料庫一起放進 `data/` 或用 `--db` 指定。

## 踩過的坑

- `AGENTS.md`、工作紀錄、決策紀錄裡不能用破折號。
- `.claude/` 不能用遠端寫檔工具寫入，改用 shell 寫。
- S4 只靠快取重跑時，必須帶上原型的 `labels_ours.csv`：抽樣會先選已標過的文章，少了它會抽到別的文章而重新問模型。

## 交接

- 下一步：開 PR 合進 main；各步驟負責人讀自己步驟的紀錄與 README。
- 交給誰／等誰：士瑋（S2、S3）、襄茗（S4）、建幃（S7）、彥勳（規範、D-004 到 D-017）
- 需要誰先交什麼：彥勳確認 D-004 到 D-007 與 D-017

## 對規範文件的影響

- 協作規範第 1 節：存放位置改為 `output/`（D-006）；S1 的定義（D-004）。
- 協作規範第 3 節：框架用名稱（D-005）；S3、S4 契約欄位（D-017）。
- 方法定稿：研究範圍改為全部主題（D-007）。

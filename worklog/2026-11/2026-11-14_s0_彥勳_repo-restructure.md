---
date: 2026-11-14
member: 彥勳
ai: Claude (Opus)
step: s0
status: 完成
branch: s0/彥勳-repo-restructure
commit: 未 commit
decisions: [D-001_worklog-in-repo.md, D-002_repo-layout-by-step.md, D-003_workload-rebalance.md]
---

# repo 改成依步驟分資料夾，加上 AI 共用指令與工作紀錄機制

## 這次做了什麼

- S1 的程式（`twnews/`、`collect.py`、`report.py`、`tests/`、README）用 `git mv` 搬到 `steps/s1_collect/`。
- 新增 `steps/s2_preprocess` 到 `steps/s8_analysis` 的骨架：每個步驟有 README（負責人、期限、輸入輸出、評估節點、怎麼跑）與 `__init__.py` 公開介面；S2、S3、S4 另有 `run.py` 範本（讀上游、契約檢查、寫檔與說明檔）。
- 新增 `common/`：`paths.py`（`NBD_DATA` 與檔名規則）、`io.py`（JSONL 讀寫、不覆蓋舊版、說明檔）、`contracts.py`（協作規範第 3 節的必要欄位與交付前檢查）、`check.py`（命令列檢查）、`frames.py`（Policy Frames 代碼表）。
- 新增 `steps/s7_eval/`：E1 到 E6b 的函式與 `Metric`（s7_metrics 的一列），E1、E2 已可跑，其他留給建幃定案。
- 新增 AI 協作機制：`AGENTS.md`、`CLAUDE.md`、`.claude/skills/handoff/`、`worklog/`、`decisions/`、`STATUS.md`、`docs/ai/chat_instructions.md`。

## 結果與數字

- `python -m pytest -q`：51 passed（S1 原本 41 個離線測試，加上共用層 10 個）。
- `python steps/s1_collect/collect.py --help`、`report.py --help` 正常。
- `python -m steps.s2_preprocess.run --help` 等三個範本可執行。

## 決定與理由

- 工作紀錄放 repo 而不是 Drive（D-001）：Claude Code 與 Codex 都能直接讀寫，且跟程式版本對得起來。
- 每次工作一個新檔、STATUS 每人只改一列：避免多人同時改同一檔造成 merge 衝突。
- AI 指令以 `AGENTS.md` 為唯一來源：Codex 原生讀取，Claude Code 用 `CLAUDE.md` 的 `@AGENTS.md` 匯入，聊天介面貼 `docs/ai/chat_instructions.md`。沒有另外做 Codex 專用 skill，因為 AGENTS.md 已涵蓋同樣流程。
- S5、S6 的 load 函式先寫簽名、內容丟 `NotImplementedError`：儲存格式還是待定案問題，先固定介面，讓 S6、S7、S8 可以先照介面寫。
- 契約檢查寫成程式（`common/contracts.py`）而不是只放在文件：交付前一行指令就能檢查，評估工具也能重用。

## 細節

- S1 搬家後在 `steps/s1_collect/conftest.py` 把該資料夾加進 `sys.path`，讓測試仍以 `twnews` 匯入。
- 跨步驟只能用公開介面由 `tests/test_contracts.py::test_steps_only_use_public_api` 檢查。
- 型別檢查把 bool 與 int 分開（Python 的 `True` 也是 int），避免 `cap_code` 被填成布林值時漏抓。
- `split_ratio` 預設目標 70／15／15，容許 ±0.02。

## 踩過的坑

- 無。

## 交接

- 下一步：由 repo 管理者的 agent 依《repo 重整指示》執行並開 PR（分支 `s0/彥勳-repo-restructure`），11/17 會議確認後合併。
- 交給誰：棨翔（S1 指令路徑改了；S5、S6 介面與 11/20 的 mock 資料）、士瑋（S2 從 `steps/s2_preprocess/run.py` 開始，S3 範本）、襄茗（S4a 範本、prompt、codebook、gold set）、建幃（`steps/s7_eval/nodes.py` 的 E3 到 E6b 與門檻）。分工依 D-003。
- 需要誰先交什麼：S5、S6 的儲存格式定案後，棨翔實作各自的 load 函式。

## 對規範文件的影響

- 協作規範第 1 節共通規則加一列「工作紀錄」，指向 repo 的 `worklog/` 與 `AGENTS.md`（已加）。

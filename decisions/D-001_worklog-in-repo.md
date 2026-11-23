---
id: D-001
title: AI 工作紀錄放在 repo 的 worklog/
status: 已定案
date: 2026-11-14
decided_by: 彥勳
steps: [all]
---

# D-001 AI 工作紀錄放在 repo 的 worklog/

## 背景

每個人用自己的 AI 工作，細節（參數、prompt、踩過的坑、沒選的選項）只留在各自的對話裡，
別人和別人的 AI 看不到。兩份 Google Doc 只記結論與規格，不適合放細節。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| repo 的 `worklog/` | 跟程式一起進版控；Claude Code 與 Codex 都能直接讀寫；PR 可以一起看 | 用聊天介面的人要自己存檔 commit |
| Google Drive 共用資料夾 | 不用會 git | 每個人的 AI 都要連 Drive 才能寫；和程式版本對不起來 |
| 兩邊都放 | 兩種人都方便 | 要維護同步 |

## 決定

放在 repo 的 `worklog/`，每次工作一個檔，檔名含日期、步驟、成員。規則寫在 `AGENTS.md`。

## 影響

- 程式：新增 `AGENTS.md`、`CLAUDE.md`、`.claude/skills/handoff/`、`worklog/`、`decisions/`、`STATUS.md`
- 下游步驟：每個人的 AI 收工時都要寫紀錄並更新 `STATUS.md` 自己那一列
- 文件：協作規範第 1 節共通規則加一列「工作紀錄」（已更新）

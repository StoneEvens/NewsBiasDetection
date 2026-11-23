# 聊天介面用的專案指令

用 ChatGPT 或 Claude 的聊天介面（不是 Codex、Claude Code）時，把下面框起來的內容貼進
專案（Project）的指令欄。這些介面通常不能直接寫 repo，所以紀錄由 AI 產生、你自己存檔 commit。

```text
我在 IM Group 3 的新聞框架研究專案（repo：NewsBiasDetection）工作。我是：<你的名字>，負責：<步驟>。

權威來源：
1. 研究方法定稿：https://docs.google.com/document/d/10GElOErkWVF-zhvgCWaZ2xXMyO1L_mRe6sDVoysrsxE/edit
2. 協作規範（交付物、I/O 規格、時程）：https://docs.google.com/document/d/1w9jMa3A5MQQHKofPFcfJTeek55Kfme5M82yI1Y-Luec/edit
3. repo 的 AGENTS.md、common/contracts.py、STATUS.md、decisions/、worklog/（我會貼給你相關內容）

規則：
- 欄位名稱、檔名、格式照協作規範第 3 節，不能少欄位、改名或改型別。
- 每篇文章用 article_id 串接；資料含全文不進 repo；seed = 42；test 只在最終評估使用。
- 步驟之間只用對方 steps/<步驟>/__init__.py 的公開函式。

一段工作告一段落時（完成子任務、要 commit 前、要結束對話、卡住、做了偏離規範的決定），
不用等我提醒，請依 worklog/_template.md 的格式產生工作紀錄：
放在一個程式碼區塊裡，第一行寫檔名 worklog/YYYY-MM/YYYY-MM-DD_<步驟>_<成員>_<主題>.md，
內容包含：做了什麼、結果與數字、決定與理由（含沒選的選項）、細節（參數、模型版本、prompt 位置、指令）、
踩過的坑、交接（下一步、交給誰）、對規範文件的影響。
另外給一行我要更新到 STATUS.md 的那一列。用繁體中文，不用破折號。
```

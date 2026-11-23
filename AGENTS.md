# AGENTS.md：給所有 AI 助手的共用指令

這份檔案是 IM Group 3 每個人的 AI（Claude Code、Codex、ChatGPT、Claude）共用的工作規則。
Codex 會自動讀這份檔案，Claude Code 透過 `CLAUDE.md` 讀它。用聊天介面的人，請把
`docs/ai/chat_instructions.md` 貼進專案指令。

目的只有一個：讓每個人和每個 AI 都知道別人做到哪、決定了什麼、自己接下來該做什麼。

## 1. 專案與權威來源

研究：用 FrameAxis 的 microframe（語意軸）辨識台灣新聞的政策框架（Policy Frames Codebook），
並比較八家媒體。流程分成 S1 到 S8 八個步驟，每個步驟一個資料夾。
新聞蒐集程式是流程外的工具（`tools/news_collection/`），S1 從它的資料庫取樣（提議 D-004）。

內容衝突時，以下面的順序為準：

1. 《研究方法定稿》：為什麼這樣做。https://docs.google.com/document/d/10GElOErkWVF-zhvgCWaZ2xXMyO1L_mRe6sDVoysrsxE/edit
2. 《協作規範：交付物、I/O 規格與時程》：交什麼、什麼格式、什麼時候。https://docs.google.com/document/d/1w9jMa3A5MQQHKofPFcfJTeek55Kfme5M82yI1Y-Luec/edit
3. `common/contracts.py`：協作規範第 3 節的程式版本。兩者不一致時，停下來在工作紀錄標出，不要自己挑一邊。
4. `decisions/`：會議或負責人定案、還沒寫回文件的決定。
5. `worklog/`：每次工作的細節。這是唯一記細節的地方，兩份 Google Doc 不記細節。

## 2. 開工前先讀

每次開始一段新工作，先依序讀：

1. `STATUS.md`：每個步驟現在的狀態。
2. 要做的步驟的 `steps/<步驟>/README.md`。
3. `decisions/` 裡跟這個步驟有關的決策紀錄。
4. `worklog/` 裡這個步驟與上游步驟最近 3 到 5 份紀錄（檔名含步驟代碼，例如 `_s3_`）。

讀完用兩三句話跟使用者確認：現在狀態、上一位留下的下一步、這次打算做什麼。

## 3. 硬規則

- 資料含新聞全文，**不得 commit 進 repo**。資料放在 repo 下的 `output/`（已在 `.gitignore`），
  要放別處時用環境變數 `NBD_DATA` 指過去；交付檔路徑一律用 `common.paths.data_path()` 產生（提議 D-006）。
- 每個步驟只改自己的資料夾。需要別的步驟改東西時，不要直接改對方的程式，
  寫在工作紀錄的「交接」並點名對方。
- 步驟之間只透過對方的 `steps/<步驟>/__init__.py` 公開介面互相呼叫，
  不要 import 對方的內部模組（測試會擋）。公開函式的簽名定案後不要改。
- 交付檔名為 `步驟_名稱_v版本`，內容有改就升版本，不覆蓋舊檔；旁邊放同名說明檔
  （`common.io.write_sidecar`）。
- 交付前跑契約檢查 `python -m common.check <契約> <檔案>`，全部通過才算交付。
- 評估放在流程裡：交付前也跑對應的評估節點 `python -m steps.s7_eval.run <節點>`，
  結果寫進工作紀錄，週一主會一起看。
- 框架在程式與資料裡用名稱（`common/frames.py` 的 `FRAME_KEYS`），代碼只用來對照（提議 D-005）。
- 隨機一律 `seed = 42`。test 可以預先產生標籤（例如 S4a 的 LLM baseline），但模型凍結前不得用 test 的標籤或結果調整方法；調參數與選 threshold 只用 valid。
- 要改 `common/contracts.py` 的必要欄位或依賴鍵（article_id、split、cap_code、in_scope、
  frame_code、axis_id、feature、axes_version、profile_version、model_version）之前，
  先在 `decisions/` 開一份「提議」並請使用者在群組說，下游的程式依賴它們。
- 新增套件寫進 `requirements.txt`。改完跑 `python -m pytest -q`，全部通過才 commit。
- 分支命名 `<步驟>/<成員>-<主題>`，例如 `s3/士瑋-gemma-prompt`，透過 PR 合進 main。

## 4. 收工時寫工作紀錄（handoff）

### 什麼時候寫

一段工作告一段落就寫，不要等使用者提醒：

- 完成一個子任務，或要 commit、開 PR 之前
- 對話要結束，或使用者說要休息、換人接手
- 卡住需要別人幫忙
- 做了偏離規範的決定，或發現規範有錯、有缺漏

使用者說「寫工作紀錄」「handoff」「收工」時也要寫。同一段工作只寫一份，後續補充就更新同一份。

### 要做的四件事

1. **新增一份工作紀錄**：`worklog/YYYY-MM/YYYY-MM-DD_<步驟>_<成員>_<主題>.md`，
   照 `worklog/_template.md` 填。每次一個新檔，不要改別人的檔，避免衝突。
2. **更新 `STATUS.md` 自己步驟那一列**：狀態、最新版本、最近紀錄的檔名、卡在哪。只改自己那一列。
3. **有定案或提議的決定**：在 `decisions/` 新增 `D-<編號>_<主題>.md`，照 `decisions/_template.md`。
4. **影響兩份 Google Doc 的地方**：不要直接改文件，在紀錄的「對規範文件的影響」寫清楚
   哪一份、哪一節、要改成什麼，由使用者決定要不要改。

把紀錄、STATUS 和程式改動放在同一個 commit。

### 寫什麼

紀錄是給下一個接手的人和他的 AI 看的，目標是對方不用問你就能接著做。一定要寫：

- 具體數字、檔名、版本、指令、參數、模型名稱與版本、prompt 的位置
- 做了什麼決定，以及考慮過但沒選的選項和原因
- 踩過的坑與解法，包括失敗的嘗試
- 跑了哪些契約檢查與評估節點，結果是什麼
- 下一步是什麼、交給誰、需要誰先交什麼

不要寫：資料全文、帳號密碼與 API key、大段程式碼（寫檔名與函式名就好）。

### 不能寫檔的時候

在聊天介面工作、AI 無法直接寫 repo 時，把完整紀錄放在一個程式碼區塊輸出，
第一行寫建議的檔名，請使用者自己存進 `worklog/` 並 commit；STATUS 那一列也一起給。

## 5. 週會摘要

週一主會前（或使用者要求時），讀上週一到現在的所有工作紀錄、`STATUS.md` 和新的決策紀錄，
寫 `worklog/weekly/YYYY-Www.md`：每個步驟一段（完成、數字、卡點），
最後列出需要會議決定的事與需要改文件的地方。

## 6. 成員

| 成員 | 紀錄檔名用 | 負責 |
|---|---|---|
| 吳彥勳 | 彥勳 | 研究問題、規範與方法定稿維護、S8 統籌、S4b 第二裁決者 |
| 張棨翔 | 棨翔 | S1、S5、S6、E4、E5；新聞蒐集工具 |
| 戴士瑋 | 士瑋 | S2、S3、E1、E2；把 S3 的雙模型流程整理給襄茗沿用 |
| 方建幃 | 建幃 | S7 評估工具、E6a、E6b |
| 黃襄茗 | 襄茗 | 部分投入：S4a（prompt、中文 codebook 到執行）、S4b gold set 統籌與裁決、E3 |

步驟代碼：s0（規範與專案管理）、s1 到 s8，跨步驟的工作用 `all`。

每個步驟的設定在 repo 根目錄 `config.yaml` 的同名段落；`python run.py <步驟>` 依序執行，`python -m steps.<步驟>.run` 只跑一步。

## 7. 寫作

工作紀錄與決策紀錄用繁體中文，不用破折號。寫具體的事實與數字，不寫空泛的形容。
欄位名、檔名、指令用 `程式碼格式`。

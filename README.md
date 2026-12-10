# News Bias Detection

IM Group 3 期末專案：用 FrameAxis 的 microframe（語意軸）辨識台灣新聞的政策框架，並比較八家媒體。

- 方法：[研究方法定稿](https://docs.google.com/document/d/10GElOErkWVF-zhvgCWaZ2xXMyO1L_mRe6sDVoysrsxE/edit)
- 交付物、I/O 規格、時程：[協作規範](https://docs.google.com/document/d/1w9jMa3A5MQQHKofPFcfJTeek55Kfme5M82yI1Y-Luec/edit)
- 每個步驟現在在哪：[`STATUS.md`](STATUS.md)
- 給 AI 的共用指令：[`AGENTS.md`](AGENTS.md)

**資料不在這個 repo。** 資料含新聞全文，只有程式碼進 repo。兩個資料夾都不進版控（D-006）：

- `data/`：工具的結果與流程的輸入：蒐集工具的資料庫 `data/news_collection/news.sqlite`、匯出 `data/news_collection/exports/`、原始 HTML `data/news_collection/html/`；Cook 全文 `data/cook_collection/`；軸準備 `data/axis_preparation/`。
- `output/`：流程每個步驟的結果，`output/<步驟>/`。

## 結構

```
AGENTS.md            所有 AI 共用的工作規則（Codex 自動讀，Claude Code 透過 CLAUDE.md 讀）
CLAUDE.md            Claude Code 入口
STATUS.md            每個步驟一列的現況，收工時各自更新
config.yaml          每個步驟的設定（一個步驟部分一段）
run.py               依序執行全部或部分步驟
common/              共用層：設定與輸出資料夾、資料路徑、讀寫與說明檔、I/O 契約與交付前檢查、框架表
steps/
  s1_collect/        S1 取樣：從蒐集工具的資料庫選文章   -> load_dataset()
  s2_preprocess/     S2 前處理與切分        -> load_articles()
  s3_topics/         S3 主題分類            -> load_topics()、in_scope_ids()
  s4_frames/         S4 框架標注            -> load_frames_llm()、load_gold()
  s5_microframe/     S5 microframe          -> load_axes()、load_scores()
  s6_frame_model/    S6 框架樣貌與判斷       -> load_profiles()、load_predictions()、predict()
  s7_eval/           S7 評估工具（E1–E6b）   -> NODES、write_metrics()
  s8_analysis/       S8 媒體框架分析（每張圖一支腳本）
tools/
  news_collection/   新聞蒐集程式（流程外的工具，只在伺服器跑）
  axis_preparation/  軸準備：從大量反義詞挑出語意軸（prepare_axes.py 是指令，axis_preparation.py 是邏輯）
  cook_collection/   抓 Cook et al. 標注資料集的全文（fetch_framing_dataset.py）
worklog/             每段工作的細節紀錄（AI 收工時寫）
decisions/           定案的決策紀錄
docs/ai/             聊天介面用的專案指令
docs/plans/          完成的計畫（R、C、D、E、F、G）與結果
tests/               共用層與步驟介面的測試
```

每個步驟的資料夾都有 README，寫負責人、期限、輸入輸出與怎麼跑；步驟用到的名單與表格放在該步驟的 `resources/`。
步驟之間只透過對方的 `__init__.py` 互相呼叫，例如：

```python
from steps.s2_preprocess import load_articles
from steps.s3_topics import in_scope_ids

articles = [a for a in load_articles() if a["article_id"] in in_scope_ids()]
```

## 設定

需要 Python 3.9 以上。

```bash
python -m venv .venv
source .venv/bin/activate            # Windows：.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                  # 應該全部通過
```

輸出預設寫到 repo 下的 `output/`。要放到別處（例如共用 Drive）時，設定環境變數指過去：

```bash
export NBD_DATA=~/GoogleDrive/IM-Group3/data          # Windows：setx NBD_DATA "G:\我的雲端硬碟\IM-Group3\data"
```

所有指令都在 repo 根目錄執行。

## 執行流程

```bash
python run.py all          # 依資料順序跑全部（約數小時，S5 embed 需要 GPU，S3、S4 需要 LM Studio）
python run.py load clean   # 只跑其中幾個部分
python -m steps.s6_frame_model.run   # 只跑一個步驟
```

執行順序依資料而不是步驟編號：load（S1）、clean、segment（S2）、embed、score（S5）、cook（S4）、topics（S3）、llm_labels（S4）、frames（S6）。
每一部分的輸出在 `output/<步驟>/`（見 `common/config.py` 的 `STEP_DIRS`），快取（斷詞、向量、語言模型答案）也在那裡，重跑只算新的部分。

原型（所有試驗、`docs/plans/`）保留在分支 `framing-analysis` 的 tag `prototype-2026-11-24`；程式註解裡的 “Plan N”（數字）指那裡的 `docs/plans/`。重建之後的計畫（字母，如 Plan G）在這裡的 `docs/plans/`。

## 交付一個步驟

1. 用 `common.paths.data_path()` 決定輸出位置，檔名 `步驟_名稱_v版本`，有改就升版本。
2. `python -m common.check <契約> <檔案>`：契約檢查全部通過。
3. `python -m steps.s7_eval.run <節點>`：跑對應的評估節點。
4. 寫工作紀錄、更新 `STATUS.md` 自己那一列（AI 會依 `AGENTS.md` 自動做）。
5. 開 PR 合進 main。

## 新聞蒐集工具

指令與說明見 [`tools/news_collection/README.md`](tools/news_collection/README.md)。
搬家後的執行方式：`python tools/news_collection/collect.py ...`、`python tools/news_collection/report.py ...`（伺服器上的排程要一起改）。

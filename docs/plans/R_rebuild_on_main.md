# Plan R：在 main 上以步驟結構重建管線

- 狀態：完成。24 Nov 提出並核准，同日完成；合併為 PR #1（`79dad58`，程式 `5dbacae`、`830ebfa`）。
- 負責人：棨翔。分支 `all/棨翔-pipeline`，從 `main` 開出。
- 原型留在 `framing-analysis`（tag `prototype-2026-11-24`，`c578dd3`），它的 `docs/plans/01` 到 `08` 與 `axis_preparation.md` 記錄每一步的試驗；程式註解裡的「Plan N」指那裡。

## 為什麼

- 組員要各自帶著自己的 AI 平行做後面的步驟。組員的重整說明（`repo-restructure-instructions.md`，14 Nov）給了每步一個資料夾的結構、所有 AI 共用的規則（`AGENTS.md`），以及留在 repo 裡的紀錄（`worklog/`、`decisions/`、`STATUS.md`）。
- 當時 `main` 只有新聞蒐集程式，`framing-analysis` 與 `main` 沒有共同歷史，所以在 `main` 上重建而不是合併：只搬最終的程式，試驗留在原型。

## 做了什麼

### 對組員說明的調整（各寫成 `decisions/` 的提案）

| 主題 | 組員的說明 | 本計畫 |
|---|---|---|
| 新聞蒐集 | `steps/s1_collect/` | 改成工具 `tools/news_collection/` |
| S1 | 蒐集程式 | 讀蒐集的資料庫、去掉不能用的文章、依月份與媒體抽樣；輸出是 S2 讀的資料集 |
| 框架 | 代碼 1 到 15 | 用框架名稱；代碼表留在 `common/frames.py` 供查詢 |
| 資料 | `NBD_DATA`，預設 repo 的 `data/` | repo 的 `output/`（gitignore），`NBD_DATA` 仍可覆寫 |
| 主題 | 只限能源、勞動、環境 | 所有主題；主題 codebook 之後再定 |
| test 集 | 在 valid 上調，test 只用一次 | 相同；從試驗選出的設定連同結果寫進 `decisions/` |

### 結構

- `common/`：`paths`、`io`、`contracts`、`check`、`frames`，加上 `config`、`log` 與共用常數（`PLACEHOLDER`）。
- `steps/s1_collect`（載入與抽樣）、`s2_preprocess`（清理、CKIP、`article_id`、`dup_group`、切分）、`s3_topics`、`s4_frames`（語言模型標籤、Cook 的標注集）、`s5_microframe`（詞彙、軸向量、偏向與強度）、`s6_frame_model`（樣貌、計分、cut-off、解釋、`predict()`）、`s7_eval`、`s8_analysis`（骨架）。
- 資源搬進使用它的步驟（`steps/<step>/resources/`），其他步驟透過該步驟的公開函式讀，不用路徑。
- 步驟之間只經過 `steps/<step>/__init__.py` 互相呼叫（測試 `test_steps_only_use_public_api`）。公開函式：S1 `load_dataset()`；S2 `load_articles()`、`clean_texts()`、`segment_texts()`；S3 `load_topics()`；S4 `load_frames_llm()`、`load_cook()`；S5 `load_axes()`、`load_scores()`、`score_texts()`；S6 `load_profiles()`、`load_predictions()`、`predict()`。
- 執行：`python run.py <step | all>` 依序跑，`python -m steps.<step>.run` 跑一步；`config.yaml` 每步一節。
- 模型標籤與向量快取從原型的 `output/` 複製，不重付。

### 沒有搬的

`_to_delete/`、`docs/notes/frame_method_pilot.*`、舊的 `llm_frames` 路徑、`output/_tmp_compare/` 的沙盒腳本，以及 `frames.py` 的試驗選項（偏向強度特徵、設計 C、pooled 最終模型、`best_f1`／`false_alarm`／`precision` cut-off、halves 比較、單獨的 `today` 與 `within_topic` 樣貌）。

## 結果

- 棨翔在 PC 上的完整執行（`python run.py all`）完全重現 S6；測試 173 個全過。
- VM 用原型快取重現：S1 到 S4 的輸出相同；S5 分數差在 1.5e-8 以內；S6 設計 A AUC 0.864、F1 0.653（相同）。
- S2 交付 `s2_articles_v1.jsonl` 通過契約檢查：12,463 篇（81 篇 udn 清理後正文為空，排除）。
- 同日：工具結果搬到 `data/`（news_collection、cook_collection、axis_preparation），工具搬到 `tools/news_collection`、`tools/cook_collection`、`tools/axis_preparation`（axis preparation 用到 S5、S6 的內部，所以放在工具）。
- 決策 D-004 到 D-017 以提案寫入。

## 與計畫不同的地方

- S7 候選指標寫在 S7 的 worklog 並註明 S6 在哪裡算，沒有接成函式（由建幃決定）。
- S6 與 S4 有些地方仍用路徑讀其他步驟的檔案；改為 `load_*` 在 Plan C 完成。

## 交給組員決定的事（當時）

- 切分規則（S2，士瑋）：先照契約 70/15/15、`dup_group` 不跨切分、seed 42。之後由 D-019（依時間切 70/20/10）決定，S6 只用 train 學在 Plan F 完成。
- 契約欄位（`common/contracts.py`，彥勳）：當時不改；模型鍵與框架名稱在 Plan C（D-024）解決。

---
date: 2026-12-04
member: 棨翔
ai: Claude (Opus 5.5)
step: all
status: 完成
branch: all/棨翔-datasets
commit: 未 commit
decisions: [D-028_cook-dataset-and-cutoff-tool.md]
---

# Plan D：Cook et al. 的資料改為自己的資料集（--dataset cook），cut-off 由工具擬合

## 這次做了什麼

- 資料集開關：`common/paths.py`（`DATASETS`、`current_dataset()`、`data_root(dataset)`、`data_path(..., dataset=)`）、`common/config.py`（`load_config(dataset=)`、`datasets:` 區塊、`step_dir(step, dataset=)`）、`common/runner.py`（`--dataset`，設定 `NBD_DATASET`；順便修好不帶參數時 `choices` 報錯的問題）；所有 `load_*` 可指定 `dataset`。
- 一次性搬移：`output/s1`..`s7` 移到 `output/news/`。
- cut-off 工具 `tools/cutoffs/fit_cutoffs.py`：`fit_share_cutoffs`、`fit_f1_cutoffs` 從 S4 搬過來；寫 `steps/s4_frames/resources/cutoffs/cutoffs_qwen_gemma.csv` 與 `data/cutoffs/report_qwen_gemma.md`。S4 讀 `llm_labels.cutoffs_file`（預設依兩個模型鍵）。
- Cook 的 S1 到 S5：`steps/s1_collect/cook.py`（從 S4 `cook.py` 搬來的載入）、`steps/s2_preprocess/cook_clean.py`（原型清理加 Cook 名單，`tidy_title_and_lead`）、S2 `split_method: given`、`resources/outlets_cook.tsv`、S5 `run_embed_from`（用 news 的詞彙計數）與 `run_score`（news 的詞分數與語料平均）、`load_axis_table()`。`steps/s4_frames/cook.py` 刪除。
- S4：`llm_labels` 每次只標自己的資料集（`labels.csv`、`vote.csv`，取代 `labels_<set>.csv`、`vote_<set>.csv`；`llm_labels.sets` 不再使用）；cook 有基準比較，news 有人工檢查表；`deliver` 在 cook 另寫 `s4_gold`。
- S6：`load_set()` 只透過契約讀一個資料集；`run_frames` 依資料集（news 設計 B、cook 設計 A），`run_compare`（設計 C、halves、各資料集的 d、pooled 模型）；news 的樣貌不做 bootstrap 與置換檢定；frame 欄位一律 `sorted(FRAME_NAMES)`；沒有文章的框架不算 word drivers。
- 契約：`validate(..., dataset=)`，媒體、70/20/10 與每篇至多 3 個框架只檢查 news；`python -m common.check` 依路徑判斷資料集（或 `--dataset`）。
- 根目錄 `run.py` 改為契約的流程（load、clean、segment、s2_deliver、cap、s3_deliver、llm_labels、s4_deliver、embed、score、s5_deliver、frames；compare 不在 all）。
- 測試：`test_cook.py`（cook 的 S1、S2、S5）、`test_llm_labels.py`（兩個資料集、cut-off 檔與工具）、`test_frames.py`（兩個資料集、compare、沒有 Cook 資料時 news 照跑）、`test_contracts.py`（資料集專屬的檢查）、`test_s2_lines.py`（`datasets:` 區塊）；S7 的測試路徑改成 `<NBD_DATA>/news/`。
- 文件：D-028、README（S1、S2、S4、S5、S6、framing）、各檔說明的路徑改成 `output/<dataset>/`。

## 結果與數字

- cut-off 工具：從 Plan C 的 Cook 答案（217 篇 train + dev）擬合，與 Plan C 的 `cutoffs.csv` 完全相同（14 個框架）。
- cook S1：274 篇可用（未抓到 75、頁面太短 3、重複 1），train 182／dev 35／test 57，與原型相同；13 家媒體。
- cook S2 `s2_articles_v1`：274 篇，清理後的標題與正文 274 篇都與原型相同；CKIP 不含標題重斷；dup_group 0；契約（cook）通過。E1：dup_rate 0。
- cook S3 `s3_topics_v1`（`cap_code_qwen`、`cap_code_gemma`）：一致 168 篇（61.3%），E2 alpha 0.634，無效 25 篇。
- cook S4：答案全部來自快取，0 失敗；基準比較與 Plan C 相同（投票 AUC 0.880、F1 0.677，對 coder 1／2 0.650／0.605）。`s4_frames_llm_v1` 274 列、`s4_gold_v1` 548 列，契約通過。
- cook S5 v1：274 篇全部有分數（`axes_zh_v2-eaddb39a`），契約通過。E4：涵蓋率 100%、非有限值 0、常數軸 0、|r| >= 0.9 的軸對 7（只有 274 篇）。
- cook S6（設計 A，與 4 Dec 比較）：語意軸 AUC 0.875／F1 0.661（0.866／0.663）；只用主題 0.802／0.557（0.762／0.564）；平均詞向量 0.870／0.622（0.867／0.645）；對個別標注者 final 0.661、coder 1 0.603、coder 2 0.595（0.663、0.604、0.602）；隨機軸：高於 90%（80%）；k = 24.6（16.2）；學習曲線 25/50/75/100% 為 0.490／0.591／0.635／0.661（0.483／0.608／0.618／0.663）。
- news S6（設計 B）：語意軸 0.929／0.719、平均詞向量 0.922／0.712、k = 18.4，與 4 Dec 完全相同；只用主題 0.800／0.546（0.800／0.547，主題欄位不再含 Cook 的原型主題）。
- compare：halves 的 d 相關平均 0.710（原型 0.709），沒有 thin 的框架；設計 C 未跑（`frames.designs` 為 A、B，11/23 決定）。
- 測試：`python -m pytest -q tests steps` 189 項與 10 個子測試通過。

## 決定與理由

- 資料集名稱 `news`、`cook`（不用 `local`：本機原型樣本已經叫 local，伺服器的全量也是同一個資料集）。
- Cook 用自己的切分；媒體、比例、至多 3 個框架的檢查只限 news（Cook 的標注者可標 4 到 7 個框架，`s4_gold` 照原樣保存）。
- Cook 斷詞不含標題，與 news 一致（使用者選的；兩個資料集計分方式相同，設計 C 才有意義）。另一個選項是沿用原型含標題、CKIP 全部命中快取，但兩個資料集的計分方式不同。
- news 的樣貌只算 d 與主題內 d：10,916 篇（伺服器 185k）× 1,023 軸做 500 次 bootstrap 與 2,000 次置換太慢；完整的描述與人工檢查表留在 Cook。
- Cook 的文章用 PC 上已抓的 274 篇，不重抓；士瑋的 gpt-oss + Gemma cut-off 到伺服器時再拿。

## 細節

- 指令（PC，`config.prototype.yaml`）：`python run.py all --config config.prototype.yaml --dataset cook`；`python run.py frames --config config.prototype.yaml`；`python run.py compare --config config.prototype.yaml`。cut-off：`python tools/cutoffs/fit_cutoffs.py --config config.prototype.yaml --answers <cook 的 labels.csv>`。
- cook 的 CKIP 與框架答案快取：開始前從 news 複製（`output/cook/s2/segment/cache`、`output/cook/s4/llm_labels/cache`）。
- `config.yaml` 的 `datasets.cook`：`preprocess`（`deliver_version: 1`、`split_method: given`、`exclude_outlets: []`、`outlets_file`）、`cap.deliver.version: 1`、`llm_labels.deliver_version: 1`、`gold_version: 1`、`axes.deliver_version: 1`。

## 踩過的坑

- cook 的 `s4_gold` 第一次交付時沒過契約（每篇至多 3 個框架），交付程式停在寫檔前，後面的 S5、S6 沒跑，使用者到 `compare` 才看到錯誤。改為這個檢查只限 news 後補跑。
- `tools/cutoffs` 讀 `labels.csv` 時空白的 `note` 變成 NaN，來源名稱多了 `|nan`，找不到模型；改為 NaN 當空字串。
- Cook 的框架順序：S4 用 codebook 的順序，S6 用字母順序（與原型的 labels.csv 相同）；工具與 S4 都用 codebook 的順序。
- 刪除權限在新的一天失效，`output/news/s6/` 裡 4 個 4 Dec 的舊檔（halves、coders、learning_curve、profile_check，現在分別在 compare 與 cook 底下）移到 `output/news/s6/_to_delete/`，請使用者自己刪。

## 交接

- 下一步：commit 並開 PR；之後到伺服器跑全量（news 與 cook）。
- 交給誰／等誰：
  - 士瑋：全量的檔案放在 `<NBD_DATA>/news/`（先用 `tools/contract_migration` 遷移欄位名）；gpt-oss + Gemma 的 cut-off 放進 `steps/s4_frames/resources/cutoffs/cutoffs_gptoss_gemma.csv`（他 12/1 的 `cutoffs.csv`，`models` 欄要是 `openai/gpt-oss-20b|think_on + google/gemma-4-31B-it|think_off`），或在伺服器上用 cook 的答案重新擬合。
  - 建幃：S7 的節點依 `NBD_DATASET` 讀資料集；E1、E2、E4 在 cook 上跑過。測試的資料夾改成 `<NBD_DATA>/news/`。
  - 襄茗：S4 的 cut-off 改由工具擬合，`llm_labels.sets` 不再使用；Cook 的標注者在 `output/cook/s4/s4_gold_v1.jsonl`。
- 需要誰先交什麼：伺服器全量前要先有 gpt-oss + Gemma 的 cut-off 檔。

## 對規範文件的影響

- 《協作規範》第 1 節：資料位置改為 `<NBD_DATA>/<資料集>/<步驟>/`，資料集 news 與 cook（D-028）。
- 《協作規範》第 3 節 S2：媒體與 70/20/10 檢查只適用於 news；S4：`s4_gold` 在 cook 為 Cook et al. 的兩位標注者，可超過 3 個框架。
- 《研究方法定稿》S4 節：cut-off 由工具在 Cook 的 train + dev 上擬合，模型或 codebook 改了才重跑；S6 節：設計 A、B 分在兩個資料集各自跑，設計 C 與 halves 在 compare。

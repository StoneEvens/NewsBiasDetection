# Plan D：Cook 改為自己的資料集，cut-off 由工具擬合

- 狀態：完成。4 Dec 提出並核准，同日完成；commit `4f713e1`，合併為 PR #9（`1149f71`）。
- 負責人：棨翔。分支 `all/棨翔-datasets`，從 `main`（`c23348b`，Plan C 之後）開出。
- 紀錄：worklog `2026-12-04_all_棨翔_cook-dataset`；決策 D-028。

## 為什麼

- 管線仍需要 Cook 才能跑：S4 `llm_labels` 在同一次執行裡問模型 Cook 的文章並擬合 cut-off，S4 `cook` 在 S4 裡準備 Cook 的文章，S5 與 S6 讀 Cook 的檔案，Cook 的主題還是原型的。
- Cook 的文章需要和我們一樣的步驟（抓取、清理、斷詞、主題、框架標籤、分數）。一條管線加資料集開關，可以重用每一步的程式與契約檔。
- cut-off 只在模型或 codebook 改變時才變，像軸檔一樣：由工具產生，管線讀取。
- 設計 C 的只用主題基準在 Cook 沒有 CAP 主題時沒有意義；cook 的執行讓 Cook 有 CAP 主題。

## 怎麼跑

```
tools/cutoffs（模型或 codebook 改變時）  ->  steps/s4_frames/resources/cutoffs/<file>.csv
python run.py all                   （資料集 news，預設）
python run.py all --dataset cook    （在 news 之後：用 news 的詞彙、向量與語料平均）
python -m steps.s6_frame_model.run compare   （需要兩者：設計 C、halves 比較）
```

cook 的結果不會流回 news；沒有 Cook 資料時 news 照跑。

## 做了什麼

### Part 1：cut-off 工具（`tools/cutoffs/`）

- 讀兩個模型在 Cook 文章上的強度（每個框架 0 到 3），來自 cook 的 `s4_frames_llm` 或一個檔案；標注者的標籤與 Cook 的切分來自 Cook 的資料檔。
- 在 Cook 的 train + dev 上依比例（預設）或 F1 擬合每個框架的 cut-off（`fit_share_cutoffs`、`fit_f1_cutoffs` 從 S4 搬過來）。
- 寫 `steps/s4_frames/resources/cutoffs/cutoffs_<key1>_<key2>.csv`（commit）與 `data/cutoffs/` 的報告。S4 讀 `llm_labels.cutoffs_file`，拒絕為其他模型或框架擬合的檔。

### Part 2：`--dataset news|cook`

- 結果放在 `output/<dataset>/<step>/`；只改輸出根目錄（`common/config.py`、`common/paths.data_root()`），檔名與讀寫不變。`load_*` 可指定 `dataset`。
- 一次性搬移：`output/s1` 到 `s7` 移到 `output/news/`；`output/s4/cook/` 與 Cook 的快取答案放進 `output/cook/`。
- `config.yaml` 的步驟設定是 news 的；`datasets: cook:` 只寫不同的部分。

| 步驟 | news | cook |
|---|---|---|
| S1 | 從 `data/news_collection/news.sqlite` 抽樣 | 讀 `data/cook_collection/` 與 Cook 的資料檔（連結、切分） |
| S2 | 以行清理（D-019），依月份切分 | 原型的清理加 Cook 名單；切分用 Cook 的（train、dev 當 valid、test） |
| S3 | CAP，兩個模型 | 同樣的 CAP 程式與模型 |
| S4 | 模型投票寫 `s4_frames_llm` | 模型投票寫 `s4_frames_llm`；標注者標籤寫 `s4_gold` |
| S5 | 詞彙、向量、分數 | 只算分數，用 news 的向量與語料平均，尺度一致 |
| S6 | 設計 B、基準、`ours` 模型、前 20 軸、樣貌 | 設計 A（用 `s4_gold` 訓練）、基準、個別標注者比較、學習曲線、`cook_coders` 模型 |
| S6 `compare` | | 設計 C（Cook 到我們）與 halves 比較 |

S4 `cook` 與 S5、S6 裡 Cook 專用的部分拿掉。

## 結果（4 Dec）

- cut-off 工具完全重現 Plan C 的 `cutoffs.csv`（Qwen + Gemma，217 篇）。
- cook：274 篇（train 182／dev 35／test 57），清理後文字與原型全部相同；CAP 一致 61.3%；S4 答案全部來自快取，基準與 Plan C 相同；設計 A AUC 0.875、F1 0.661（之前 0.866、0.663）；對標注者 0.603、0.595。
- news：設計 B 與 4 Dec 完全相同（0.929、0.719）。
- compare：halves 相關 0.710（原型 0.709）。
- 途中發現：`s4_gold` 沒過每篇至多 3 個框架的檢查（Cook 的標注者最多標 7 個），改為這個檢查與媒體、切分檢查一樣只限 news。
- 測試 189 個全過。

## 決定（4 Dec）

- 資料集名稱 `news` 與 `cook`（「local」已指 PC 上的原型樣本，D-027）。
- 契約檢查：Cook 用自己的切分；D-019 的切分規則與媒體、比例檢查只用在 news，其他檢查兩者都用。
- 士瑋的 cut-off：只用我們的資料（Qwen + Gemma）在 PC 上建與測；他的 gpt-oss + Gemma 檔在搬到伺服器時再用。
- Cook 的文章：用 PC 上已抓的 274 篇，不重抓。
- Cook 斷詞不含標題，與 news 相同（D-019），所以 Cook 的 CKIP 重跑。
- news 的樣貌只算 d 與主題內 d；bootstrap 與置換檢定留在 Cook（有人工檢查的那邊）。

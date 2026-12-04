# S7 評估工具

| 項目 | 內容 |
|---|---|
| 負責人 | 建幃（與士瑋） |
| 期限 | 第一版 11/24，之後持續 |
| 輸入 | 各步驟交付檔（用各步驟的 load 函式讀） |
| 輸出 | 每次執行一份 `<NBD_DATA>/s7/runs/*.csv`；S7b 彙整成 `s7_metrics_v1.csv` 與 `s7_eval_report_v1.md` |
| 公開介面 | `NODES`、`Metric`、`write_metrics()` |
| 評估節點 | E1–E6c |
| 怎麼跑 | `python -m steps.s7_eval.run E1` |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 7 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s7` 的紀錄。

評估放在流程裡：每個負責人交付前自己跑對應節點，週一主會一起看結果再調整。
節點函式的簽名與回傳格式（`Metric`）不要改；衡量方式由建幃在 `nodes.py` 內定案。

## E2 整體與逐主題一致性

```bash
python -m steps.s7_eval.run E2
python -m steps.s7_eval.run E2 --input /path/to/topics.jsonl --output-dir output/s7
```

省略 `--input` 時沿用 S3 的 `load_topics()` 讀最新交付檔。每篇都必須有兩個模型的 `cap_code_<模型鍵>`（鍵依 config，D-024；例如 `cap_code_gptoss`、`cap_code_gemma`），值為整數或 null。直接指定 JSONL 支援 UTF-8 BOM 與空白行，不需要 agree、cap_code 或 article_id。

指標對齊 `evaluation_v2.eval_e2.s3_eval()`：total、valid_count、missing_count、consensus_count、consensus_rate、alpha。共識率分母是全部文章，α 只用兩模型皆非缺值的配對，保留不一致配對；空資料、無有效配對或標籤無變異時 α 為 null。舊 model_agreement 名稱改為 consensus_rate，不再直接信任上游合併的 agree 欄位。

逐主題以「選這一類／選其他類」計算二元 nominal α 及原始一致率，包含代碼 0「無政策議題／其他」。每個主題都用同一批雙模型皆有標籤的文章。原始一致率是雙方皆選該類或皆選其他類的篇數，除以有效配對篇數。有任一模型缺值的文章排除於逐主題指標。JSON 的 `per_topic` 記錄 `alpha`、`agreement_rate`、有效篇數、各模型選到的篇數、兩個模型都選到及僅一個選到的篇數。CSV 與指標 JSONL 的逐類指標為 `alpha_topic_<代碼>` 與 `agreement_rate_topic_<代碼>`。沒有有效配對時兩項都為 `null`，有效配對沒有標籤變異時 α 為 `null`。

除了 `runs/` 的 CSV，另產生 `s7_e2_metrics_vN.jsonl` 與 `s7_e2_result_vN.json`，版本自動遞增。完整結果保留與 `evaluation_v2` 對齊的七個整體欄位。省略 `--output-dir` 時輸出至 `<NBD_DATA>/<資料集>/s7/`。α 的參考區間僅供判讀。

公開函式的 human_sample 參數仍保留，若手動提供則額外計算 human_agreement，不影響對齊的六項指標；CLI 預設不提供人工資料。

```bash
python -m common.check s7_metrics output/<dataset>/s7/s7_e2_metrics_v1.jsonl
python -m unittest steps.s7_eval.test_e2_native steps.s7_eval.test_e4_native -v
```

## E3 雙模型框架標註一致性

```powershell
python -m steps.s7_eval.run E3 --strength-agreement --input path/to/s4_frames_llm_v2.jsonl --output-dir output/s7
```

`--strength-agreement` 直接使用 GPT 與 Gemma 在 `votes` 裡的 0–3 分，逐框架及合併全部配對計算有序 Krippendorff’s α、線性加權 Cohen’s κ、完全同分比例與差最多一級比例。完整 JSON 附 4×4 計數矩陣，列與欄的模型鍵分別由 `matrix_rows` 和 `matrix_columns` 指定，順序都是 0、1、2、3。結果衡量合併前強度的一致性，使用加總門檻的 S4 人工效度另行驗證。

省略旗標可重現歷史二元診斷。

```powershell
python -m steps.s7_eval.run E3 --input path/to/s4_frames_llm_v2.jsonl --output-dir output/s7
```

E3 讀取 `votes` 的兩份獨立框架強度。依 S4 的 `present_at: 2`，每模型每框架的 0、1 視為未出現，2、3 視為出現。每個框架各算一個 nominal Krippendorff’s α，整體 α 合併所有「文章 × 框架」的二元配對後計算。沒有變異時 α 為 `null`。缺完整雙模型強度的文章另計篇數。

沒有 S4 交付 JSONL 時，可以用同批的 `s4/llm_labels/labels_ours.csv`，E3 依 `doc_id` 與模型對齊。省略 `--input` 時讀目前資料集的最新 S4 交付檔。輸出為 `s7_e3_result_vN.json`、`s7_e3_metrics_vN.jsonl`、`runs/<時間>_E3.csv` 及同名說明檔。人工效度另與人工標籤比對。

## E4 已接線：S5 矩陣可用性與軸間冗餘

在 repo 根目錄執行：

```bash
python -m steps.s7_eval.run E4
```

預設從 `<NBD_DATA>/s5/score` 讀取；未設定 NBD_DATA 時就是 repo 的 `output/<dataset>/s5/score`。需要 `bias.npy`、`docs.csv`、`axes.csv`、`info.json`。依矩陣旁的 docs.csv 列序及 axes.csv 欄序讀取，left/right 對應負端/正端。此版只檢查 bias，不讀框架標籤，也不重跑 embedding 或模型。

亦可指定資料夾與應計分母體：

```bash
python -m steps.s7_eval.run E4 --score-dir /path/to/s5/score --expected-docs /path/to/expected_articles.csv
```

`--expected-docs` 可選，CSV 需有 `article_id` 或 `doc_id`。它應是上游應計分文章名單，不能用已成功計分的 docs.csv 代替母體。未提供時，涵蓋率為 null。

輸出：

- `<NBD_DATA>/s7/runs/<時間>_E4.csv`：沿用 S7 指標格式，附 sidecar。
- `<NBD_DATA>/s7/s7_e4_metrics_vN.jsonl`：保留型別、可跑契約檢查的交付檔，版本自動遞增，附來源與程式 SHA-256 sidecar。
- `<NBD_DATA>/s7/s7_e4_result_vN.json`：與 evaluation_v2 的 `e4()` 回傳 dict 相同的完整 17 欄結果，保留缺漏／非預期文章 ID、無效文章／軸、常數軸清單、高相關軸對與相關係數。與 metrics 使用相同版本，另附來源說明；既有結果不覆蓋。外部 `run_e4_stone` 的包裝檔中，此 dict 位於 `result` 欄位。

CSV／JSONL 供統一彙整，完整 JSON 供診斷與追溯。兩者取自同一次 E4 計算，不重算相關矩陣。公開節點仍回傳 `list[Metric]`，介面不變。

```bash
python -m common.check s7_metrics output/<dataset>/s7/s7_e4_metrics_v1.jsonl
python -m unittest steps.s7_eval.test_e4_native -v
```

檢查納入軸數、涵蓋率、非有限值、常數軸、高相關軸對（|r| ≥ 0.9）。只有非有限值數量 0 有明確通過判準，其他項目保持 passed=null。執行碼 0 表示完成計算，不代表所有研究目標通過；請閱讀各列 passed。

`e4_io.py` 是 S7 暫用的 D-009 交付格式 adapter，因 S5 `load_scores()` 尚未實作。它不 import S5 內部模組。`e4_checks.py` 移植自 evaluation_v2 的既有 E4 檢查，repo 執行時不依賴外部 evaluation_v2 資料夾。`NODES["E4"]` 的原公開簽名保留，scores 為 adapter 提供的 values／article_ids／expected_article_ids mapping，frames_llm 參數保留但此診斷不使用。

這些診斷不驗證框架語意覆蓋、人類合理性或優於隨機軸；不會自動刪軸。若後續用診斷選軸，應另限 train 資料。

目前本機只用舊版 168 軸資料驗證原生 CLI，新版 1,023 軸輸出仍待提供。E6a 的 repo 原生指令仍未接線，外部 evaluation_v2 報表稽核入口保留。

## E6c Topic Control 已接線

在 repo 根目錄執行：

```bash
python -m steps.s7_eval.run E6c --input /path/to/topic_control.json
```

省略 `--input` 時，讀取 `<NBD_DATA>/s6/s6_topic_control_vN.json` 的最新版本。上游目前尚未自動產生這個檔案，需要先匯出；此命令不會訓練 Topic-controlled 模型，也不會從最終模型 train_scores 推測測試結果。一般 `E6a` 節點仍未接線，Topic Control 獨立命名為 `E6c`。

自 2026-11-28 起，CLI 節點由 `E6a_topic_control` 改為 `E6c`，Metric 的 node 與 CSV 標籤也統一為 E6c。新結果檔名為 `s7_e6c_metrics_vN.jsonl`／`s7_e6c_result_vN.json`，版本從新名稱的 v1 開始；舊版 topic_control 結果保留，不覆蓋或搬移。輸入的 `s6_topic_control_vN.json` 名稱與內容不變，核心公式與完整 JSON 欄位不變。

輸入 JSON 必須包含以下欄位：

| 欄位 | 格式與意義 |
|---|---|
| article_ids | N 個唯一非空字串，依共同文章列序排列 |
| frame_names | K 個唯一框架名稱，依共同矩陣欄序排列；正式研究使用對齊的 14 框架 |
| real | N×K 的 0/1 共同參考標籤，不接受缺值 |
| topics | N 個非空主題名稱或整數代碼 |
| base_scores、tc_scores | 原始與 Topic-controlled 模型的 N×K 有限連續分數 |
| base_pred、tc_pred | 各模型依已凍結門檻得到的 N×K 0/1 預測 |
| min_per_class | 可選，預設 5；Within-topic 每 Topic×Frame 正負例各至少幾篇 |
| scope／split、data_kind | 建議填寫，記錄 test／valid／OOF、人工或 LLM 參考標籤、是否示範資料；另存 sidecar，不改 v2 result 格式 |

兩模型須使用相同文章、相同框架順序、共同參考標籤與資料切分。上游應先依 ID 對齊再匯出，只有一份 article_ids 無法獨立證明兩模型的實際列序。不得在 test 調門檻，也不能把相同原模型輸出複製兩份當作 Topic Control。Baseline 指原始 Microframe 模型，不是 GPT-4o／SemEval；沿用 F1 函式時終端印出的文獻 baseline 只是參考。

程式內使用 v2 同簽名核心：

```python
from steps.s7_eval.topic_control_checks import topic_control
result = topic_control(
    base_scores, tc_scores, real, topics, base_pred, tc_pred,
    min_per_class=5, frame_names=frames,
)
```

公開統一節點介面為 `NODES["E6c"](data)`，data 為上述已讀取 dict，回傳 `list[Metric]`。CLI 只計算一次，同時保存：

- `<NBD_DATA>/s7/runs/<時間>_E6c.csv`：彙整與逐框架 Metric。
- `<NBD_DATA>/s7/s7_e6c_metrics_vN.jsonl`：可檢查契約的 typed Metric。
- `<NBD_DATA>/s7/s7_e6c_result_vN.json`：與 `evaluation_v2.topic_control()` 完全相同的完整 dict，包含 baseline、topic_controlled、delta、label_reference、per_frame、within_topic、excluded_groups 與 notes。

各輸出附來源與程式 SHA-256 說明檔，版本遞增、不覆蓋舊結果。`passed` 保持 null，不擅自設定研究成功門檻。AUC 單一類別、常數分數 R²、無符合條件 Within-topic 群組皆依 v2 保存 null；有任一框架 R² 未定義時，全框架 mean_topic_r2 也為 null，另報有效框架平均與數量。

可覆寫輸入的最低樣本數：

```bash
python -m steps.s7_eval.run E6c --input /path/to/topic_control.json --min-per-class 5
```

提供一份 4 篇、1 框架、min_per_class=1 的合成範例，僅供試用，不能當研究結果：

```bash
python -m steps.s7_eval.run E6c --input steps/s7_eval/examples/topic_control_example.json
python -m common.check s7_metrics output/<dataset>/s7/s7_e6c_metrics_v1.jsonl
python -m unittest steps.s7_eval.test_topic_control_math steps.s7_eval.test_topic_control_native -v
```

本機合成範例實跑的完整 JSON 已逐欄確認與 v2 相等，35 列 Metric 通過契約。尚未取得兩模型在真實新資料上的逐篇輸出，因此沒有新增正式 Topic Control 成績。

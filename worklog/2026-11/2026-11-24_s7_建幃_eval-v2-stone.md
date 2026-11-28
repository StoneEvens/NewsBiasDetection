---
date: 2026-11-24
member: 建幃
ai: Codex
step: s7
status: 進行中
branch: main（未建立分支，未 commit）
commit: 未 commit；閱讀基準 79dad58
decisions: []
---

# evaluation_v2 接上 Stone 矩陣與報表格式，完成舊資料 E4 與 E6a 稽核

## 這次做了什麼

- 依使用者指定，維持 `C:/NTU/im/evaluation_v2` 獨立工具形式；未將本次工具誤稱已整合進本 repo 的 S7 CLI。
- 閱讀 README、STATUS、S5/S6/S7 README、D-009 至 D-016，以及 S4/S5/S6/S7 最近工作紀錄。
- 新增外部入口 `python -m evaluation_v2.run_e4_stone` 與 `python -m evaluation_v2.run_e6a_stone`。前者直接計算矩陣，後者稽核 A/B 的交付報表。
- 本 repo 的 S5 `load_scores()`、S6 `load_predictions()` 尚未實作，故從明確指定的交付檔讀取；沒有 import 其他步驟內部模組，沒有修改 S5/S6 或契約。

## 結果與數字

- 使用者表示不知道新版輸出位置，可能尚未輸出。本機只找到舊版 `C:/NTU/im/output/output`；新 repo 沒有輸出資料。
- 舊版 E4：12,424 篇 × 168 軸；對舊原始取樣 12,544 篇的涵蓋率 99.0434%，缺少 120 篇，非有限值 0，常數軸 0，高相關軸對 7（|r| ≥ 0.9）。沒有用相關結果刪軸。
- 舊版 E6a A:axes：Cook test 57 篇，Micro-F1 0.658960，Macro-F1 0.617584，上游 Mean AUC 0.8630。
- 舊版 E6a B:axes：自有新聞 CV 9,850 篇，Micro-F1 0.689304，Macro-F1 0.656641，上游 Mean AUC 0.9180。
- 另稽核相同設計的 topic_only 與 mean_vector；不納入 C/pooled。
- 結果與來源 SHA-256：`C:/NTU/im/output_test/stone_legacy/s7_e4_v1.json`、`s7_e6a_v2.json`；報告 `s7_eval_report_v1.md`，指標 `s7_metrics_v1.jsonl`／`.csv`。
- `evaluation_v2` 的 32 項單元測試通過；`common.check s7_metrics` 對 107 列全部通過。

## 決定與理由

- 新版採 A/B 分開報告的格式，但不能拿舊版 168 軸矩陣套上新版 1,023 軸定義，也不能將工作紀錄中的新版 0.653／0.717 當成本次實跑。
- E6a 從每框架 with_frame、marked、四位小數 precision 唯一還原整數 TP，計算 Micro/Macro/Per-frame F1，並核對 recall、f1、ALL。不能唯一還原時直接報錯，要求原始預測或計數。
- E6a 標為 `audited_from_report`。沒有原始測試預測，不能獨立驗證 ID、split、fold、threshold 洩漏；AUC／區間只轉錄上游。
- 最終模型 NPZ 的 train_scores 保留為 OOF 診斷，不作 A test／B 外層 CV 的替代。
- 未新增團隊方法定案，不新增決策檔。

## 細節

下列指令在 `C:/NTU/im` 執行，輸出檔已存在時請升版本，不覆蓋：

```powershell
python -m evaluation_v2.run_e4_stone --score-dir output/output/05_score --expected-docs output/output/01_load/articles_meta.csv --output output_test/stone_legacy/s7_e4_v1.json
python -m evaluation_v2.run_e6a_stone --frames-dir output/output/08_frames --output output_test/stone_legacy/s7_e6a_v2.json
python -m unittest discover -s evaluation_v2 -p "test_*.py" -v
```

在本 repo 根目錄執行契約檢查：

```powershell
python -m common.check s7_metrics C:/NTU/im/output_test/stone_legacy/s7_metrics_v1.jsonl
```

實際 Python：`C:/Users/方/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe`。PATH 無 python；未安裝依賴、未重訓。輸出沒有新聞全文。新版 `s5/score` 與 `s6` 使用相同外部入口，範例見外部 `evaluation_v2/README.md`。

## 踩過的坑

- 新 repo 的公開 load 介面仍是 NotImplementedError，無法經它們讀取新版預測。
- git 初次只讀查詢被 ownership 檢查擋下，以單次 `git -c safe.directory=...` 讀取，沒有改全域 git 設定。
- 產生彙整檔時先誤用本 repo cwd 下的相對路徑，未寫入檔案；改用絕對路徑後完成。CSV 與 JSONL 同名的 sidecar 共用 `s7_metrics_v1.md`。

## 交接

- 下一步：棨翔提供新版 S5/S6 實際輸出；建幃用新版路徑重跑並另存版本，才可完成新版 E4/E6a。
- 交給誰／等誰：棨翔提供 `s5/score/{bias.npy,docs.csv,axes.csv,info.json}`、`s6/{evaluation.csv,info.json}`；應計分清單由 S2/S5 提供。
- E6a 完整獨立重算還需 A test／B 外層 CV 的逐篇 reference、scores、predictions 及 split／fold／凍結 threshold。另可交 coders.csv 作每位標注者比較。
- E4 原生入口已依後續使用者要求接線，詳見下方補記；E6a 原生入口仍未接線。

## 對規範文件的影響

無直接修改。S5/S6 新版資料尚未取得，不能據本次舊版結果更新研究方法中的新版成績。若採用報表稽核，需在評估程序清楚標示它與逐篇獨立重算的差別。

## 後續補記：原生 `python -m steps.s7_eval.run E4`

使用者追問原生 E4 指令如何接線，本次已完成本機修改，尚未 commit 或推送。

- `steps/s7_eval/e4_checks.py`：移植外部 evaluation_v2 的 E4 核心檢查，讓 Stone 單獨取得 repo 即可用，不依賴外部資料夾。
- `e4_io.py`：S7 專用 D-009 adapter；預設 `<NBD_DATA>/s5/score`，支援明確指定 score_dir、expected_docs，不 import S5 內部模組。
- `nodes.py`：保持 `e4_axes_quality(axes, scores, frames_llm)` 簽名，實作矩陣檢查並回傳 list[Metric]。scores mapping 含 values、article_ids、expected_article_ids；此診斷不使用 frames_llm。
- `run.py`：加入 INPUTS["E4"]；CLI 可指定 `--score-dir` 與 `--expected-docs`；輸出 CSV 及自動升版本的 typed JSONL。JSONL 以 `common.paths.data_path()` 建立路徑，寫出前做 s7_metrics 契約驗證，兩種輸出都用 `write_sidecar()` 記錄來源與程式 SHA-256。
- `__init__.py`：write_metrics 的時間檔名改為含秒與微秒，採 exclusive write，避免原先同分鐘重跑覆蓋。
- 原生 E4 的 6 項整合測試通過：預設路徑、外部母體、版本遞增、不覆蓋、缺檔／維度錯誤、非有限值診斷及 E4 專用選項限制。
- 全庫 `python -m pytest` 無法執行：本機 runtime 沒有 pytest，亦缺既有上游測試所需的 scipy、scikit-learn、PyYAML 等依賴。未安裝或變更全域環境，未 commit。新增測試以標準 unittest 執行，仍可由 pytest 收集。
- 初次失敗測試發現 Windows 的 mmap 被錯誤 traceback 保留而鎖住 bias.npy，已改為一般 np.load，讀完即關閉檔案；重跑 6 項全過。
- 本機實際執行：在 repo 根目錄設定 `NBD_DATA=C:/NTU/im/output_test/stone_native`，執行 `python -m steps.s7_eval.run E4 --score-dir C:/NTU/im/output/output/05_score --expected-docs C:/NTU/im/output/output/01_load/articles_meta.csv`。
- 結果仍為舊版 12,424 × 168，涵蓋率 99.0434%，非有限值 0、常數軸 0、高相關軸對 7，與外部入口相符。
- 交付 `C:/NTU/im/output_test/stone_native/s7/s7_e4_metrics_v1.jsonl` 的 5 列通過 `python -m common.check s7_metrics ...`；同目錄 runs/ 有 CSV 與 sidecar。
- `steps/s7_eval/README.md` 已補 Stone 自行使用指令。新版 1,023 軸尚未實跑；E6a 原生 CLI 留待後續工作，不宣稱已接。
- 使用者再次要求試跑後，以相同舊資料指令重跑原生 E4，退出碼 0；自動另存 `C:/NTU/im/output_test/stone_native/s7/s7_e4_metrics_v2.jsonl` 與 `runs/20261124_214016_705692_E4.csv`，保留 v1。結果一致，v2 的 5 列亦通過 `common.check s7_metrics`。

## 後續補記：E2 對齊 evaluation_v2

- 使用者指出舊 E2 只有 agree 共識率而沒有 alpha，要求原生節點輸出與 evaluation_v2 對齊。
- 新增 `steps/s7_eval/e2_checks.py`，沿用 evaluation_v2 的 s3_eval 計算與解讀；不依賴外部資料夾。
- `nodes.py` 的 E2 改由兩模型原始標籤計算 total、valid_count、missing_count、consensus_count、consensus_rate、alpha，不直接使用 agree。公開簽名與可選 human_sample 保留。
- `run.py` 加 E2 專用 `--input` JSONL 入口；省略仍走 S3 公開 load_topics()。另輸出自動升版本的 typed metrics JSONL 及與 evaluation_v2 七欄完全一致的 result JSON，附 sidecar。
- E2／E4 原生 10 項整合測試通過；測試包含缺值、分歧、空資料、常數標籤、錯誤合併 agree、原始雙模型欄位必要性與 CLI。
- 1,000 篇樣本實跑：total=1000、valid_count=980、missing_count=20、consensus_count=850、consensus_rate=0.85、alpha=0.8011211000462309。結果在 `C:/NTU/im/output_test/stone_native/s7/s7_e2_result_v1.json`，六列 metrics 在同目錄 `s7_e2_metrics_v1.jsonl`，契約檢查全部通過。
- 額外逐欄比對 evaluation_v2：E2 的七個結果欄位完全相等；E4 舊版 12,424 × 168 的五列 Metric（含 note／passed／n）也完全相等。
- E6a 原生入口仍未接線，不宣稱所有 E 節點都已完成。沒有改既有契約或上游程式，沒有推送或發布。

## 再次稽核：完整輸出並未全部對齊

- 本次只檢查與重跑測試，未修改評估程式。以暫存 NBD_DATA 執行 E2／E4 CLI，不覆蓋既有結果。
- E2：1,000 篇實際寫出的 result JSON 七欄與 evaluation_v2 完全相等；另比對 6 種空資料、缺值、常數、完美一致、分歧等案例，全數一致。可選 human_sample 仍是原生額外功能，不在 v2 標準輸出內。
- E4：核心函式 AST 與 evaluation_v2 相同，實際五列 Metric 也完全相等；但原生只輸出彙整 metrics JSONL／CSV，沒有保存 v2 的完整 17 欄結果 dict。因此缺少 missing_article_ids、unexpected_article_ids、invalid_article_ids、nonfinite_axis_ids、常數軸清單、高相關軸對明細及其他 metadata 的完整結果檔，不能稱為完整輸出已對齊。
- 原生 E4 CLI 只讀 bias，外部 run_e4_stone 還能指定 intensity；這是介面能力差異。
- E6a：原生仍是 NotImplementedError、CLI 尚未接線；v2 已有 f1 與 Stone 報表稽核入口，尚未對齊。
- E6a Topic Control：v2 有工具，原生 NODES 沒有對應節點，尚未對齊。
- E1 在 v2 無對應工具，無法作同項比較；E3/E5/E6b 在 v2 本階段不執行，原生仍保留未實作骨架。
- 確認原生 CLI 的 INPUTS 只有 E1/E2/E4，E3/E5/E6a/E6b 都以退出碼 2 回報未接線。
- E2／E4 原生 10 項整合測試通過。先前「E4 對齊」僅指核心計算與五列指標，不應擴大為完整輸出欄位一致。

## 後續修正：E4 同時保留 Metric 與完整 result

- 使用者明確要求保留 Metric CSV／JSONL 與完整 result JSON，已完成本機修改。
- `nodes.py` 新增共用 `evaluate_e4()` 保留完整 dict；原 `e4_axes_quality(axes, scores, frames_llm)` 簽名及 `list[Metric]` 回傳不變。CLI 取同一次完整計算結果產生五列 Metric，沒有重算相關矩陣。
- `run.py` 在寫出 `s7_e4_metrics_vN.jsonl` 時，同版另存 `s7_e4_result_vN.json`，保留 evaluation_v2 的完整 17 欄結果，包含缺漏文章、無效文章／軸、常數軸與高相關軸對明細。各檔附 sidecar，既有結果拒絕覆蓋。
- `README.md` 已補雙格式用途及檔案位置。原生 CLI 目前仍只檢查 bias，本次不擴充 intensity，也不修改 E6a。
- E2／E4 原生共 12 項測試通過；新增／擴充檢查涵蓋完整 JSON、缺漏 ID、非有限值與常數軸明細、版本保留及既有結果不覆蓋。
- 舊資料實跑產生 `C:/NTU/im/output_test/stone_native/s7/s7_e4_result_v3.json`、`s7_e4_metrics_v3.jsonl` 及 `runs/20261124_223830_140345_E4.csv`，結果為 12,424 × 168、涵蓋率 99.0434%、非有限值 0、常數軸 0、高相關軸對 7。
- 與外部 `output_test/stone_legacy/s7_e4_v1.json` 的 result 逐欄比對：完整 17 欄完全相等；五列 metrics 與完整 JSON 中的 metrics 也完全相等。`common.check s7_metrics` 對 v3 的五列全部通過，git diff --check 通過。
- 新版 1,023 軸資料仍未取得；全庫 pytest 因既有環境缺依賴尚未執行。本次未 commit 或推送。

## 後續接線：E6a_topic_control

- 使用者要求接上 Topic Control，已新增原生 `python -m steps.s7_eval.run E6a_topic_control`。一般 E6a 分類節點仍未接線，不把它與補充實驗混為一談。
- `topic_control_checks.py` 移植 v2 完整核心；`e6a_checks.py` 移植 v2 F1，供 Topic Control 使用。兩者在 repo 內自足，不需外部 evaluation_v2。
- `topic_control_io.py` 讀取 `--input` 指定的 JSON；省略時讀最新 `<NBD_DATA>/s6/s6_topic_control_vN.json`。驗證必要陣列、唯一 article_ids 與列數；核心驗證矩陣、框架名、主題、有限分數及二元標籤。
- 單一輸入包含 article_ids、frame_names、real、topics、base_scores、tc_scores、base_pred、tc_pred，可附 min_per_class（預設 5）、scope／split、data_kind。CLI `--min-per-class` 可覆寫檔案設定。
- 不能由單一 ID 清單證明兩模型上游實際對齊；不訓練模型、不選 threshold、不由模型最終 OOF 取代真正 test／外層 CV，不複製同一份輸出冒充控制組。
- `nodes.py` 登錄 `NODES["E6a_topic_control"](data)`，回傳 list[Metric]；CLI 同次計算保留完整 result。輸出 CSV、版本化 `s7_topic_control_metrics_vN.jsonl`／`s7_topic_control_result_vN.json` 與 sidecar，記錄來源／程式 SHA-256、欄序、支援數與資料性質。
- 完整 result 與 v2 相同，包括原始／控制／差值、標籤參照、逐框架、Within-topic 與排除原因。不擅設 passed，未定義值保留 null。
- 加入 `examples/topic_control_example.json`：4 篇、1 框架的合成資料，min_per_class=1，data_kind 明確標示非研究結果。README 已寫實際輸入要求、指令與限制。
- E2／E4／Topic Control 的 23 項測試通過，涵蓋 v2 數學測試、預設讀最新版本、CLI 支援數覆寫、缺值／重複 ID、完整 JSON 與契約、不覆蓋。
- 在 repo 根目錄設定 `NBD_DATA=C:/NTU/im/output_test/stone_native_topic_control_example`，執行 `python -m steps.s7_eval.run E6a_topic_control --input steps/s7_eval/examples/topic_control_example.json` 成功。
- 合成示範結果為 `s7/s7_topic_control_result_v1.json`、`s7_topic_control_metrics_v1.jsonl` 與 `runs/20261124_224800_127085_E6a_topic_control.csv`。35 列通過 common.check；完整 JSON 與外部 evaluation_v2 逐欄完全相等。這些數字不能作為正式研究結果。
- 尚需棨翔交付兩模型同批真實文章的原始分數與凍結預測，以及共同 reference、Topic 與 ID／框架順序。上游尚未自動匯出本輸入檔，本次沒有改 S6。
- 未新增套件或修改契約。全庫 pytest 仍因既有環境缺依賴未執行；未 commit 或推送。

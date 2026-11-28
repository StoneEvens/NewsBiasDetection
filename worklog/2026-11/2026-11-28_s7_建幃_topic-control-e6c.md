---
date: 2026-11-28
member: 建幃
ai: Codex
step: s7
status: 完成
branch: EVAL
commit: 本次尚未 commit；既有 HEAD 為 6a9f9e4
decisions: [D-018_topic-control-e6c.md]
---

# Topic Control 統一改名 E6c

## 這次做了什麼

- 依使用者要求將正式節點從 `E6a_topic_control` 改為 `E6c`，同步 CLI、NODES、Metric node、終端文字、CSV 標籤與新結果檔名。
- 保留 Metric CSV／JSONL 與完整 result JSON；新的型別化指標與結果使用 `s7_e6c_metrics_vN.jsonl`、`s7_e6c_result_vN.json`，舊檔不搬移或覆蓋。
- 保留 S7 舊 Python 函式名稱作 alias；新增外部 evaluation_v2 的 `eval_e6c.py` import 入口，舊 import 仍可用。
- 更新 README 與外部效度／信度／解釋性對照文件的節點名稱；歷史交接紀錄保留當時名稱。

## 結果與數字

- 24 項 E2／E4／Topic Control 相關測試通過，新增確認 E6c node、CSV 名稱、結果版本與舊結果保留。
- 全庫 pytest：197 項測試與 10 個子測試通過，耗時 166.86 秒；僅有既有 urllib3 缺少非必要 PySocks 的警告。使用工作區暫存依賴及單執行緒設定，沒有更改依賴或上游程式。
- 實跑合成範例，產生 `C:/NTU/im/output_test/stone_e6c_example/s7/s7_e6c_result_v1.json` 與 `s7_e6c_metrics_v1.jsonl`；35 列指標通過 `common.check s7_metrics`。
- 完整 JSON 與外部 `evaluation_v2.eval_e6c.topic_control()` 逐欄完全相等；確認新舊 v2 import 指向同一函式。
- 本次輸出只有合成資料，不是正式研究結果；沒有訓練或重跑真實模型。

## 決定與理由

- 使用者明確指定工具名稱，記錄為 D-018；只改編號與交付命名，不改效度指標定義或通過門檻。
- 輸入檔與計算不變，避免需要 S6 同步改資料契約。新的結果前綴獨立計算版本，避免覆蓋歷史輸出。
- E6a 分類與 E6c Topic Control 保持分開，一般 E6a CLI 仍未接線。

## 細節

在 Stone repo 根目錄執行：

```bash
python -m steps.s7_eval.run E6c --input topic_control.json
python -m steps.s7_eval.run E6c --input steps/s7_eval/examples/topic_control_example.json
```

省略 input 時仍讀 `<NBD_DATA>/s6/s6_topic_control_vN.json` 最新版本。`--min-per-class` 規則不變。

本機實跑指定 NBD_DATA 為 `C:/NTU/im/output_test/stone_e6c_example`，Python 使用既有 bundled runtime；未新增套件或更動全域環境。

## 踩過的坑

- 工作開始前已有另一份方法文件紀錄的本機刪除變更；未還原、未納入本次修改。
- 原來的 topic_control 結果檔名沒有 E 編號，這次一併改為 e6c 前綴，以便直接辨識節點。

## 交接

- 棨翔使用新 CLI 名稱 E6c，仍需交付同批文章的兩模型原始分數、凍結預測、參考標籤、Topic、ID 與框架欄序。
- 本次只完成本機修改；尚未 commit／推送到既有 PR。

## 對規範文件的影響

研究方法與協作規範的 Topic Control 編號改列 E6c；公式、指標與資料需求維持原定義。未直接修改 Google Doc。

# S7 評估工具

| 項目 | 內容 |
|---|---|
| 負責人 | 建幃（與士瑋） |
| 期限 | 第一版 11/24，之後持續 |
| 輸入 | 各步驟交付檔（用各步驟的 load 函式讀） |
| 輸出 | 每次執行一份 `<NBD_DATA>/s7/runs/*.csv`；S7b 彙整成 `s7_metrics_v1.csv` 與 `s7_eval_report_v1.md` |
| 公開介面 | `NODES`、`Metric`、`write_metrics()` |
| 評估節點 | E1–E6b |
| 怎麼跑 | `python -m steps.s7_eval.run E1` |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 7 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s7` 的紀錄。

評估放在流程裡：每個負責人交付前自己跑對應節點，週一主會一起看結果再調整。
節點函式的簽名與回傳格式（`Metric`）不要改；衡量方式由建幃在 `nodes.py` 內定案。

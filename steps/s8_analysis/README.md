# S8 媒體框架分析

| 項目 | 內容 |
|---|---|
| 負責人 | 全組 |
| 期限 | 12/9 |
| 輸入 | s2（outlet、camp、month）、s3（cap_code）、s6（pred_frames、關鍵軸） |
| 輸出 | 圖表與其資料檔、案例 |
| 公開介面 | 無（終端步驟） |
| 評估節點 | 無 |
| 怎麼跑 | 每張圖一支腳本，放在 `figures/`，例如 `python -m steps.s8_analysis.figures.frames_by_outlet` |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 8 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s8` 的紀錄。

每張圖附產生它的資料與程式，圖改了可以重畫。圖表依文件 design system：黑白灰、極簡。

彥勳的論證鏈評估與媒體比較在 `yanxun/`（說明與結果：`docs/evaluation/logic_chain.md`）。

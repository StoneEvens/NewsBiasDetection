# S6 框架樣貌與判斷

| 項目 | 內容 |
|---|---|
| 負責人 | 棨翔 |
| 期限 | 12/2 |
| 輸入 | s4_frames_llm（train）、S5 分數 |
| 輸出 | 框架樣貌、判斷結果、解釋（格式待定案） |
| 公開介面 | `load_profiles()`、`load_predictions()`、`predict()` |
| 評估節點 | E5、E6a、E6b |
| 怎麼跑 | `python -m steps.s6_frame_model.run` |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 6 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s6` 的紀錄。

`predict()` 是全組共用介面，S7 與 S8 都直接呼叫，簽名定案後不要改。

原型（棨翔）：混合 essence（D-010），設計 A 與 B（D-013），指標（D-014），解釋（D-015）。輸出 `output/s6/`；`predict()` 等三個介面待實作。

# S6 框架樣貌與判斷

| 項目 | 內容 |
|---|---|
| 負責人 | 棨翔 |
| 期限 | 12/2 |
| 輸入 | 只透過 `load_*`：s2_articles、s3_topics、S4（news：s4_frames_llm；cook：s4_gold）、S5 分數與詞層級檔 |
| 輸出 | `output/<dataset>/s6/`（評估、最終模型、樣貌、解釋）；`output/news/s6/compare/`（設計 C、halves） |
| 公開介面 | `load_profiles()`、`load_predictions()`、`predict()` |
| 評估節點 | E5、E6a、E6b |
| 怎麼跑 | `python -m steps.s6_frame_model.run frames [--dataset cook]`；兩個資料集都跑完後 `python -m steps.s6_frame_model.run compare`（Plan D） |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 6 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s6` 的紀錄。

`predict()` 是全組共用介面，S7 與 S8 都直接呼叫，簽名定案後不要改。

原型（棨翔）：混合 essence（D-010），設計 A 與 B（D-013），指標（D-014），解釋（D-015）。輸出 `output/<dataset>/s6/`；`predict()` 等三個介面待實作。

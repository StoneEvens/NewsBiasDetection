# S5 建立 microframe

| 項目 | 內容 |
|---|---|
| 負責人 | 棨翔 |
| 期限 | S5a 11/20、S5b 11/25 |
| 輸入 | s2_articles（範圍待定案） |
| 輸出 | 語意軸定義、文章 microframe 分數（格式待定案） |
| 公開介面 | `load_axes()`、`load_scores()`、`load_words()`、`load_axis_table()`（皆可指定 `dataset`） |
| 評估節點 | E4 |
| 怎麼跑 | `python -m steps.s5_microframe.run embed`（需要 GPU）；`python -m steps.s5_microframe.run score` |

規格以協作規範第 3 節與 `common/contracts.py` 為準；方法細節見方法定稿第 5 節。
目前進度看 repo 根目錄的 `STATUS.md`，細節看 `worklog/` 裡步驟代碼為 `s5` 的紀錄。

11/20 前先給建幃讀取介面與一小份 mock 資料，讓評估工具不必等正式資料。
儲存格式定案後：在 `__init__.py` 實作兩個 load 函式（簽名不變）、在 `decisions/` 寫決策紀錄、在協作規範補上欄位。

原型（棨翔）：語意軸在 `resources/axes/`，停用詞在 `resources/stopwords/`。儲存格式見 D-009；軸集合見 D-012；軸準備工具 `python tools/axis_preparation/prepare_axes.py`。

cook 資料集（Plan D）：`embed` 不嵌入，用 news 的詞彙計數；`score` 用 news 的詞分數與語料平均，所以兩個資料集在同一個尺度。先跑 news。

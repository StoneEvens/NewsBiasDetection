# 計畫紀錄

每個計畫先寫在棨翔的 roadmap（Claude Doc），核准後才寫程式；完成後最終版本（含結果）存在這裡，並從 roadmap 移除。進行中的計畫只在 roadmap。

| 計畫 | 內容 | 完成 | 合併 |
|---|---|---|---|
| [R](R_rebuild_on_main.md) | 在 main 上以步驟結構重建管線 | 24 Nov | PR #1 |
| [C](C_contract.md) | 輸入與輸出照契約 | 4 Dec | PR #8 |
| [D](D_cook_dataset.md) | Cook 改為自己的資料集，cut-off 由工具擬合 | 4 Dec | PR #9 |
| [E](E_attention_experiments.md) | 句子層級計分、注意力與 S6 模型的延伸試驗 | 9 Dec | 未合併（分支 `all/棨翔-attention`） |
| [F](F_s6_predict.md) | S6 只用 train 學，`predict()` 與交付物 | 8 Dec | 10 Dec |
| [G](G_s6_context.md) | S6 模型加上字詞權重與修飾詞（`ours_context`，預設） | 10 Dec | 10 Dec |

原型（Plan 1 到 8 與 axis preparation）的計畫在分支 `framing-analysis`（tag `prototype-2026-11-24`）的 `docs/plans/`；程式註解裡的「Plan N」（數字）指那裡。

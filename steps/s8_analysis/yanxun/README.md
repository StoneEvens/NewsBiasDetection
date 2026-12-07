# S8：彥勳的論證鏈評估與媒體比較

| 項目 | 內容 |
|---|---|
| 負責人 | 彥勳（S8 統籌） |
| 輸入 | `output/` 的 2026-12-03 共用資料包、`output/s6/`（S6 原型：pooled 與 cook_coders 模型）、`output/e5/` |
| 輸出 | `output/s8/yanxun/` |
| 說明與結果 | `docs/evaluation/logic_chain.md` |

```bash
python -m steps.s8_analysis.yanxun.chain_eval          # 幾秒；不需要分數矩陣
python -m steps.s8_analysis.yanxun.within_frame_axes   # 需要 s5_bias_v1.npy，約 2GB 記憶體
python -m steps.s8_analysis.yanxun.gap_checks          # 約 10 秒；不需要大檔案
python -m steps.s8_analysis.yanxun.local_checks        # 需要 s2_articles_v2.jsonl 與 s5_bias_v1.npy，約 3GB 記憶體
```

- `chain_eval.py`：LLM 標籤與 Cook 人工標籤（環節 2）、E5 摘要（環節 4）、框架層級可解釋性：essence 與權重是否一致、兩種排序的前幾條軸（環節 5）、各媒體的框架比例與扣掉議題組成後的差異（環節 6）。
- `within_frame_axes.py`：同一議題、同一框架內，媒體在語意軸上的差異，並以打亂媒體標籤當對照（環節 7）。
- `gap_checks.py`、`local_checks.py`：方法文件第 1 章尚未檢驗的項目（RQ3 多元性、結論穩定性、樣貌來源、無框架文章、主題字、轉載一致、文章長度），方法與結果見 `docs/evaluation/chapter1_gaps.md`。

只讀檔案，不 import 其他步驟的程式；預測框架用 pooled 模型的 out-of-fold 分數與 S6 的門檻，等 S6 的 `predict()` 完成後改用公開介面。E6 由建幃負責，這裡不計算。

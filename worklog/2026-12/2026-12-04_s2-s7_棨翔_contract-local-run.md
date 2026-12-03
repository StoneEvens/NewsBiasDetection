---
date: 2026-12-04
member: 棨翔
ai: Claude (Opus)
step: s2-s7
status: 完成（待 commit）
branch: all/棨翔-contract
commit: 未 commit
decisions: [D-024_model-keys-from-config.md, D-025_s6-topic-half-weights.md, D-026_s5-word-level-deliverables.md, D-027_local-prototype-run.md]
---

# Plan C：本機原型樣本照契約重跑 S2–S6，S6 只透過 load_* 讀取

## 這次做了什麼

- 原型的 `output/`（11/24）整個移到 `backup/output_prototype_2026-12-03/`（`.gitignore` 加 `backup/`），新的 `output/` 照契約重建；S1 樣本、CKIP 快取、詞向量快取、Cook 的準備結果與 Cook 的框架答案從備份沿用。
- 設定：`config.prototype.yaml`（`extends: config.yaml`，只寫不同處），`load_config` 支援 `extends`（D-027）。
- S2：`preprocess.split_method: random`（D-027）；原型樣本只有 10 個月，月份切不到 70/20/10。
- S3：CAP 可用 LM Studio（`backend: lmstudio`），先送一個請求讓模型載入；失敗的請求重跑會再問。
- 模型鍵（D-024）：`common/models.py`；`s3_topics` 的 `cap_code_<鍵>`、`s4_frames_llm` 的 `votes` 鍵都來自 config；契約檢查改為恰好兩個、每列相同。S7 E2 改用 `topic_codes`。遷移工具 `tools/contract_migration/migrate.py model-keys`。
- S4：`llm_labels` 的本機文章改讀 `s2_articles`（不再依賴 S5 的 `docs.csv`）；投票模型直接取 `cap.models`（與 S3 同一份清單、同一組鍵），S4 專用設定放 `llm_labels.model_options.<鍵>`，試用模型放 `extra_models`（D-024）；快取鍵不變，答案全部沿用。
- S5：交付檔加 `s5_vocabulary`、`s5_word_scores` 與 `load_words()`（D-026）；`axes_version` 的 MD5 不再受換行符號影響（Windows 的 CRLF 原本會得到 `97861c43`，現在與士瑋的 `eaddb39a` 相同）；`info.json` 的路徑改用 `/`。
- S6：本機文章只透過 `load_articles`、`load_topics`、`load_frames_llm`、`load_scores`、`load_words` 讀取，以 `frames_all` 訓練；主題群組改為權重矩陣，不一致的文章各 1/2（D-025）；文章詞數由 `tokens` 重建。Cook 的主題沿用原型（`output/s4/cook/topics.csv`）。

## 結果與數字

- S2 `s2_articles_v2`：10,969 篇（udn 排除；7 篇清理後無正文），train 7,679／valid 2,194／test 1,096；25 個 dup_group（50 篇）。新清理讓每篇的正文都與原型不同，CKIP 全部重斷（使用者的 GPU）。
- S3 `s3_topics_v1`：`cap_code_qwen`、`cap_code_gemma`；一致 66.7%（7,317 篇）；無效 Qwen 1、Gemma 549（都是給多個主題）。第一輪 Gemma 有 1,318 個請求因 LM Studio 卸載模型而失敗，重跑補齊。
- S4 `s4_frames_llm_v2`：10,969 篇，全部重問（約 22,000 個請求），0 失敗；Cook 274 篇的答案來自快取，cut-off 與原型完全相同；平均每篇 2.40 個框架（原型 2.38），865 篇沒有框架。
- S5 v1：1,023 條軸（`axes_zh_v2-eaddb39a`），10,916 篇有分數，詞彙 38,249（原型 42,150）；只有 87 個新詞需要嵌入。與原型共同的 10,914 篇，各軸 bias 的相關中位數 0.989（最低 0.973）。
- S6（與 11/24 原型比較）：

| | 原型 AUC / F1 | 本機 AUC / F1 |
|---|---|---|
| A 語意軸 | 0.864 / 0.653 | 0.866 / 0.663 |
| A 只用主題 | 0.765 / 0.544 | 0.762 / 0.564 |
| A 平均詞向量 | 0.866 / 0.648 | 0.867 / 0.645 |
| B 語意軸 | 0.924 / 0.717 | 0.929 / 0.719 |
| B 只用主題 | 0.774 / 0.493 | 0.800 / 0.547 |
| B 平均詞向量 | 0.918 / 0.710 | 0.922 / 0.712 |

  - 設計 A 各框架 F1 有 4 個變動（Fairness +0.12、Quality_of_life +0.11、Public_opinion +0.10、Policy −0.03）：Cook 的分數用新的詞彙與語料平均重算（`run cook`），測試集只有 57 篇，一篇就差很多。對個別標注者：final 0.663、coder 1 0.604、coder 2 0.602（原型 0.653、0.600、0.598）。
  - 設計 B 各框架 F1 差距都在 ±0.025 內。
  - 隨機軸：A 我們的軸高於 80% 的隨機軸組（原型 85%）；B 高於 25%（原型 45%），B 的語意軸仍與隨機軸差不多。
  - blend 的 k：ours 18.4（原型 15.6）、cook_coders 16.2（16.2）。
  - `frame_essence_top20.csv`（ours 模型）與原型的前 20 條軸平均重疊 13.1 條（Health_and_safety 7、Quality_of_life 9 最少，Crime_and_punishment 18 最多）：標籤全部重問、主題改用 CAP 加 1/2 權重，前 20 條的排序有變。
- 測試：`python -m pytest -q tests steps` 185 項與 10 個子測試通過；`python -m common.check` 對 S2、S3、S4、S5 交付檔全部通過。

## 已知問題與待辦

- 設計 C 的 topic-only 沒有共同欄位（Cook 用原型主題、我們用 CAP），結果不可解讀，等 Cook 拆分時給 Cook CAP 主題。
- 士瑋的全量要：遷移欄位名稱（`migrate.py model-keys --s3 gpt=gptoss,gemma=gemma --s4 gpt=gptoss,gemma=gemma`）、S5 重新交付以補詞層級檔（升版本）。S4 的模型改由 `config.yaml` 的 `cap.models` 決定，他的 `config.s4_gptoss.yaml` 不必再列模型。
- `python -m steps.s6_frame_model.run` 不帶參數會出錯（預設 `all` 的 argparse 問題），要寫 `frames`。
- 下一步：Cook 拆分（`--dataset`）與 cut-off 工具（Plan C 延後項目）；伺服器上的全量跑。

---
date: 2026-12-04
member: 棨翔
ai: Claude (Opus 5.5)
step: all
status: 完成
branch: all/棨翔-contract
commit: a138444（程式與決策）；本紀錄的補充與評估節點結果在其後的 commit
decisions: [D-024_model-keys-from-config.md, D-025_s6-topic-half-weights.md, D-026_s5-word-level-deliverables.md, D-027_local-prototype-run.md]
---

# Plan C：本機原型樣本照契約重跑 S2 到 S6，兩個模型的欄位依 config 命名，S6 只透過 load_* 讀取

## 這次做了什麼

- 原型的 `output/`（11/24 的結果）整個移到 `backup/output_prototype_2026-12-03/`（`.gitignore` 加 `backup/`），新的 `output/` 照契約重建。沿用：S1 樣本、CKIP 快取、詞向量快取、Cook 的準備結果與 Cook 的框架答案快取。
- 設定：`load_config` 支援 `extends:`；新增 `config.prototype.yaml`，只寫本機與 `config.yaml` 不同的設定（D-027）。
- S2：`deliver.py` 加 `preprocess.split_method`（`month` 預設，`random` 給本機）與 `split_random()`。
- S3：`cap.py` 可用 LM Studio（`backend: lmstudio`，原生 API、thinking 關閉），先送一個請求讓模型載入再並行，`ERROR` 的請求重跑會再問；`deliver.py` 寫 `cap_code_<模型鍵>`。
- 兩個模型的鍵（D-024）：新增 `common/models.py`；模型只在 `cap.models` 宣告，S4 用同樣兩個模型投票，`llm_labels.models` 改為 `model_options.<鍵>` 與 `extra_models`；`common/contracts.py` 檢查恰好兩個 `cap_code_<鍵>` 與兩個 `votes` 鍵。
- S4：`llm_labels.py` 的本機文章改讀 `s2_articles`（不再依賴 S5 的 `docs.csv`）；`deliver.py` 的 `votes` 鍵依 `cap.models`。
- S5：交付檔加 `s5_vocabulary`、`s5_word_scores` 與 `load_words()`（D-026）；`axes_version` 與 `axis_file_md5` 不受換行符號影響；`info.json` 的路徑用 `/`。
- S6：`frames.py` 的本機文章只透過 `load_articles`、`load_topics`、`load_frames_llm`、`load_scores`、`load_words` 讀取，以 `frames_all` 訓練；主題群組改為權重矩陣（`topic_weights`、`group_matrix`），不一致的文章各 1/2（D-025）；`cohens_d` 可加權；文章詞數由 `tokens` 重建（`token_counts`）。
- S7（建幃的資料夾，已經他同意）：`e2_checks.py`、`nodes.py` 改用 `common.models.topic_codes`；`test_e2_native.py` 加一個不同模型鍵的測試。
- 新工具 `tools/contract_migration/migrate.py model-keys`：把舊交付檔的模型欄位改名，複製到新資料夾，不動原檔。
- 文件：D-024 到 D-027、D-020 與 D-022 加註、`decisions/README.md`、S3 與 S7 的 README、`frames.py` 的說明、`STATUS.md` 的 s5、s6 列。

## 結果與數字

- S2 `s2_articles_v2`：10,969 篇（udn 排除；7 篇清理後無正文），train 7,679／valid 2,194／test 1,096；25 個 `dup_group`（50 篇）。`python -m common.check s2_articles` 全部通過。E1：`dup_rate` 0.0046，各家 1,568 篇（ltn 1,561）。
- S3 `s3_topics_v1`（`cap_code_qwen`、`cap_code_gemma`）：一致 7,317 篇（66.7%）；無效 Qwen 1、Gemma 549（都是一次給多個主題）。`common.check s3_topics --s2` 全部通過。E2：total 10,969、valid_count 10,420、consensus_rate 0.667、alpha 0.666（士瑋的全量為 0.706）。
- S4 `s4_frames_llm_v2`：10,969 篇，0 失敗；Cook 274 篇的答案全部來自快取，`cutoffs.csv` 與原型完全相同；平均每篇 2.40 個框架（原型 2.38），865 篇沒有框架，2,363 篇超過 3 個。`common.check s4_frames_llm` 全部通過。
- S5 v1（`axes_zh_v2-eaddb39a`，與士瑋的全量相同）：1,023 條軸、10,916 篇有分數、詞彙 38,249（原型 42,150）；只有 87 個新詞需要嵌入。與原型共同的 10,914 篇，各軸 bias 相關中位數 0.989（最低 0.973）。`common.check s5_axes` 全部通過。E4：涵蓋率 99.52%（`--expected-docs` 用 `s2_articles` 的全部文章）、非有限值 0、常數軸 0、|r| >= 0.9 的軸對 0。
- S7 的 `s7_e2_metrics_v1.jsonl`、`s7_e4_metrics_v1.jsonl`：`common.check s7_metrics` 全部通過。
- S6（與 11/24 原型比較）：

| | 原型 AUC / F1 | 本機 AUC / F1 |
|---|---|---|
| A 語意軸 | 0.864 / 0.653 | 0.866 / 0.663 |
| A 只用主題 | 0.765 / 0.544 | 0.762 / 0.564 |
| A 平均詞向量 | 0.866 / 0.648 | 0.867 / 0.645 |
| B 語意軸 | 0.924 / 0.717 | 0.929 / 0.719 |
| B 只用主題 | 0.774 / 0.493 | 0.800 / 0.547 |
| B 平均詞向量 | 0.918 / 0.710 | 0.922 / 0.712 |

  - 設計 A 有 4 個框架的 F1 變動（Fairness_and_equality +0.12、Quality_of_life +0.11、Public_opinion +0.10、Policy_prescription_and_evaluation −0.03），其餘不變；對個別標注者 final 0.663、coder 1 0.604、coder 2 0.602（原型 0.653、0.600、0.598）。
  - 設計 B 各框架 F1 差距都在 ±0.025 內。
  - 隨機軸：A 我們的軸高於 80% 的隨機軸組（原型 85%）；B 高於 25%（原型 45%）。
  - blend 的 k：ours 18.4（原型 15.6）、cook_coders 16.2（16.2）。
  - `frame_essence_top20.csv`（ours 模型）與原型的前 20 條軸平均重疊 13.1 條（Health_and_safety 7、Quality_of_life 9 最少，Crime_and_punishment 18 最多）。
- 測試：`python -m pytest -q tests steps` 185 項與 10 個子測試通過。

## 決定與理由

- 本機用原型的文章重跑，不重新抽樣：S4 的答案、CKIP 與詞向量快取都能沿用；確認可行後才到伺服器跑全量。
- 本機隨機切分（D-027）：樣本只有 2026-01..2026-10，任何月份切點都到不了 70/20/10 ±2%（最接近 68/24/8）。考慮過放寬容許誤差、改依日期切，都偏離 D-019 更多；重新抽 2021 年起的樣本則什麼都不能沿用。
- 模型欄位依 config 的鍵命名（D-024）：考慮過沿用 `gpt`／`gemma` 並在說明檔記錄實際模型，或改成中性的 `a`／`b`，都看不出是哪個模型。之後再調整為模型只在 `cap.models` 宣告一次，S4 直接用同一組鍵。
- 不一致主題各 1/2（D-025）：「null 當一個群組」會讓最大、主題最雜的群組權重最高，把主題差異帶回 essence；「依代碼組合分群」群組太碎；「排除」丟掉三成的主題資訊。只有一個模型給出代碼時也給 1/2，不讓沒有共識的主題拿到全部權重。
- S4 重問所有清理後正文改變的文章：新的清理規則讓 10,976 篇正文全部改變（原型會替換媒體名稱、正文含標題），所以全部重問。
- 詞層級的 S5 檔加進契約（D-026），不讓 S6 讀 S5 的工作檔；文章詞數由 `tokens` 重建，不另交付。

## 細節

- 本機指令（Windows，`NBD_venv`）：
  - `python -m steps.s2_preprocess.run segment --config config.prototype.yaml`（CKIP，GPU），之後 `deliver`
  - `python -m steps.s3_topics.run cap --config config.prototype.yaml`（LM Studio 載入 `qwen/qwen3.5-9b` 與 `google/gemma-4-e4b`，關閉自動卸載），之後 `deliver`
  - `python -m steps.s4_frames.run llm_labels --config config.prototype.yaml`，之後 `deliver`
  - `python -m steps.s5_microframe.run embed score --config config.prototype.yaml`、`python -m steps.s4_frames.run cook --config config.prototype.yaml`，之後 `python -m steps.s5_microframe.run deliver --config config.prototype.yaml`
  - `python -m steps.s6_frame_model.run frames --config config.prototype.yaml`
  - `python -m steps.s7_eval.run E1`、`E2`、`E4 --expected-docs <s2 全部文章的 doc_id 清單>`
- 模型：CAP 與框架標注都是 `qwen/qwen3.5-9b`（鍵 `qwen`）與 `google/gemma-4-e4b`（鍵 `gemma`），LM Studio 原生 API，thinking 關閉。CAP 的 prompt 與類別：`steps/s3_topics/cap.py`、`resources/cap/categories.json`（士瑋的），`max_chars` 3000；框架 prompt 不變（`steps/s4_frames/llm_labels.py`，`chars` 1500）。
- 嵌入：Qwen/Qwen3-Embedding-4B，bfloat16；軸檔 `axes_zh_v2.csv`。
- 士瑋的全量遷移：`python tools/contract_migration/migrate.py model-keys --data <資料夾> --out <新資料夾> --s3 gpt=gptoss,gemma=gemma --s4 gpt=gptoss,gemma=gemma`；已在他的 186,327 篇 S3 與 185,252 篇 S4 上試過，契約通過。
- 原型的結果在 `backup/output_prototype_2026-12-03/`（11/25、12/1 的進度報告引用其中的 S6 結果與 `_scratch/`）。

## 踩過的坑

- CAP 第一次試跑，每個模型前 8 個請求得到 `HTTP 500 Model does not exist`：LM Studio 在第一個請求時才載入模型，並行送出的其他請求先失敗。改為先送一個請求。
- 全量 CAP 時 Gemma 有 1,318 個請求失敗（`Model is unloaded` 616、`Model does not exist` 624、`Failed to load model` 78）：LM Studio 中途卸載 Gemma。關閉自動卸載後重跑補齊；原本失敗的請求會被當成已完成，改為重跑時再問。
- `axes_version` 用檔案的原始位元組算 MD5，Windows 的 checkout（`core.autocrlf true`，CRLF）得到 `97861c43`，士瑋在 Linux 得到 `eaddb39a`。改為先把換行統一成 LF；本機 S5 交付檔重寫。
- `info.json` 的 `axis_file` 在 Windows 寫成反斜線，Linux 讀不到。改用 `/`，讀取時也容許反斜線。
- 我的工作 VM 只有 3 GB 記憶體，S6 的設計 B 平均詞向量跑到一半中止；S6 改在使用者的電腦跑。
- `python -m steps.s6_frame_model.run` 不帶參數會出錯（預設 `all` 與 argparse 的 `choices` 衝突，原本就有），要寫 `frames`。
- `cap.py` 用了 `config_keys` 卻沒有 import，第一次試跑才發現；之後改完都跑 `pyflakes`。

## 交接

- 下一步：棨翔 push 並開 PR 合進 `main`。之後回到 Plan C 延後的兩件事：Cook 拆成自己的資料集（`--dataset`）與 cut-off 工具；接著在伺服器跑全量。
- 交給誰／等誰：
  - 士瑋：用遷移工具把全量的 S3、S4 改成 `cap_code_gptoss`／`votes.gptoss`；S5 重跑 `deliver`（升 `axes.deliver_version`）以補 `s5_vocabulary`、`s5_word_scores`；S4 的模型改由 `config.yaml` 的 `cap.models` 決定，`config.s4_gptoss.yaml` 不必再列模型，gpt-oss 的 `think: true` 已在 `llm_labels.model_options`。
  - 建幃：`steps/s7_eval/e2_checks.py`、`nodes.py` 改用 `common.models.topic_codes`（已同意）；E2 在本機的 `cap_code_qwen`／`cap_code_gemma` 上跑過。
  - 襄茗：S4 的投票模型設定位置改了（D-024），`STATUS.md` 的 s4 列仍寫等 D-017，請更新。
- 需要誰先交什麼：伺服器全量跑之前，士瑋的檔案要先遷移。

## 對規範文件的影響

- 《協作規範》第 3 節 S3：`cap_code_gpt`、`cap_code_gemma` 改為 `cap_code_<模型鍵>`，鍵來自 `config.yaml` 的 `cap.models`（D-024）。
- 《協作規範》第 3 節 S4：`votes` 的鍵與 S3 相同；S4 用 S3 的兩個模型投票（D-021、D-024）。
- 《協作規範》第 3 節 S5：交付檔加 `s5_vocabulary_v<N>.txt` 與 `s5_word_scores_v<N>.npy`（D-026）；D-023 的儲存格式仍待確認。
- 《研究方法定稿》S6 節：主題內 essence 的主題群組來自 S3 的 CAP，兩個模型不一致時各 1/2（D-025）。

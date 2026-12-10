# Plan C：輸入與輸出照契約

- 狀態：完成。2 Dec 提出，3 Dec 在士瑋的 PR #4 到 #7 合併後（`4b992db`）縮小範圍並定案，棨翔核准；士瑋、建幃同意模型鍵的改法與遷移工具。4 Dec 完成（`a138444`、`a644683`），合併為 PR #8（`c23348b`）。
- 負責人：棨翔。分支 `all/棨翔-contract`。GPU 步驟（CKIP、CAP、S4 重問）在棨翔的 PC 上跑，其餘用 CPU。
- 紀錄：worklog `2026-12-04_all_棨翔_contract-local-run`；決策 D-024 到 D-027。

## 為什麼

- `main` 上的 S2 到 S5 已經照契約讀寫（各步驟的 `deliver.py`、`load_scores()`，D-019 到 D-023），士瑋的交付物通過契約檢查。
- 我們本機的 `output/` 還是 24 Nov 的原型，`s2_articles_v1` 沒通過切分檢查，也沒有 S3 到 S5 的交付物。
- S6 的 `frames.py` 仍讀原型的工作檔（`topics.csv`、`vote_ours.csv`、`score/bias.npy`、`embed/…`），是唯一要改的程式。

## 做了什麼

1. 原型的 `output/` 整個移到 `backup/output_prototype_2026-12-03/`（gitignore，不再改）；本機設定放在 `config.prototype.yaml`，只寫與 `config.yaml` 不同的部分（`load_config` 新增 `extends:`）。
2. 在原型樣本上重跑 S2 v2（新清理規則：去掉 udn、樣板行、標題不進 tokens、近似重複）；清理後的文字每篇都與原型不同，所以 CKIP、CAP、S4 都要重跑。
3. S3：本機設定接 LM Studio 的 Qwen 與 Gemma 跑 CAP。
4. S4：清理後文字改變的文章重問模型，沒變的保留答案；用原本的 `cutoffs.csv`。
5. S5：詞彙與分數用 CPU 從新的 tokens 重算，詞與軸向量快取沿用。
6. S6 只透過 `load_articles`、`load_topics`、`load_frames_llm`、`load_scores` 讀 S2 到 S5，用 `frames_all` 訓練。
7. 模型鍵由設定檔決定：S3、S4 各宣告兩個模型的短鍵（如 `qwen`、`gemma`），S3 寫 `cap_code_<key>`，S4 的 `votes` 用同樣的鍵，說明檔記錄鍵對應的完整模型名稱；`common/models.py` 讓讀取方拿到鍵，契約檢查改為恰好兩個 `cap_code_<key>` 與相符的 `votes` 鍵；建幃的 S7 也改用它。
8. 遷移工具 `tools/contract_migration/`：把現有交付物的模型欄位改成新形式（士瑋的 `cap_code_gpt` 改 `cap_code_gptoss`、`votes.gpt` 改 `votes.gptoss`），並把鍵寫進說明檔。

## 結果

- S2 `s2_articles_v2`：10,969 篇，隨機 70/20/10，契約通過。
- S3 `s3_topics_v1`：兩個模型一致 66.7%；Qwen 無效 1 篇、Gemma 549 篇（都是多主題答案）。第一次跑因 LM Studio 卸載模型漏了 1,318 個 Gemma 答案，已補問。
- S4：Cook 的 274 篇答案來自快取（cut-off 不變），我們的 10,969 篇全部重問。
- S5、S6 完成；每個交付物通過 `common.check`；遷移工具在士瑋的全量 S3、S4 檔上測過；測試 185 個全過。
- 與 24 Nov 比較：設計 A micro-F1 0.663（原 0.653），設計 B 0.719（原 0.717），設計 B 每個框架在 ±0.025 內；前 20 個樣貌軸平均重疊 13.1 個。
- 順便修好：`axes_version` 受換行符號影響（Windows 得到 `97861c43`），現在與士瑋一樣是 `eaddb39a`。
- 4 Dec 調整（棨翔）：兩個模型只在 `cap.models` 宣告一次，S4 用同樣兩個投票（D-021）並從那裡拿鍵；`llm_labels.models` 拿掉，S4 專用設定放 `llm_labels.model_options.<key>`，試驗模型放 `llm_labels.extra_models`。快取答案保留原鍵，21,938 個本機答案全部命中，重建的 S4 檔逐列相同（記在 D-024）。

## 決定（3 Dec）

- 欄位名稱：模型名稱來自設定檔，程式適用任兩個模型；士瑋的舊檔用遷移工具改名（改動 D-020、D-022，記在 D-024）。
- S4：只重問清理後文字改變的文章。
- S6 主題分歧的文章：一半權重（D-025）。兩個模型同意算 1；不同意時兩個主題各 1/2；只有一個模型有效時該主題 1/2；兩個都無效時不進主題內樣貌，其他地方照用。群組大小、`min_group_side`、群組權重 n1·n0/(n1+n0) 與 blend 的 k 的變異都用加總的權重。
- S5 詞層級檔：`s5_vocabulary_v<N>.txt` 與 `s5_word_scores_v<N>.npy` 加入契約（D-026），S6 從 S2 tokens 與詞彙重建文章詞數，不再讀 `doc_term.npz`。
- 本機切分：原型樣本只有 2026-01 到 2026-10，依月份切不到 70/20/10，所以本機改為隨機切（`preprocess.split_method: month | random`，預設 `month`，D-019 不變；整個 `dup_group` 一起抽）。本機 test 不比 train 晚，S7 依時間的檢查在本機沒有意義（D-027）。

## 延後到 Plan D

Cook 當作自己的資料集（`--dataset`、`output/<dataset>/`）與 cut-off 工具。

---
date: 2026-11-28
member: 士瑋
ai: Claude Code (Opus)
step: s4
status: 完成
branch: s4/士瑋-gptoss-labels
commit: 未 commit
decisions: [D-020_s4-gptoss-all-articles.md]
---

# S4 用 gpt-oss-20b 標完 185,257 篇的框架（Cook F1 0.609），並補上 reasoning_effort 與 per_month: all

## 這次做了什麼

- 依 S3 的模型（D-019），用 openai/gpt-oss-20b 跑 S4 的 `cook` 與 `llm_labels`，資料是 s2_articles_v2 與 S5（Qwen3-Embedding-4B）在 2021-01 到 2026-10 語料上的結果。
- 重新抓 Cook et al. 的文章全文：`python tools/cook_collection/fetch_framing_dataset.py --contact example@gmail.com`，353 個連結中 338 篇成功（184 直接、127 繁體版本、42 Internet Archive），2 篇太短，13 篇失敗（FT 中文網付費 6、路透中文網 robots 不允許且無存檔 6、404 1）。需要 `opencc-python-reimplemented`（工具本身就要求，但沒寫進 `requirements.txt`）。
- 程式改動（向下相容）：
  - `steps/s3_topics/topics.py`：`LMStudio` 的 openai API 有設定 `reasoning_effort` 時才送。
  - `steps/s4_frames/llm_labels.py`：`make_client` 傳 `reasoning_effort`；`per_month` 接受 `all`（不抽樣）。
  - `tests/test_llm_labels.py`：加 `test_per_month_all_and_reasoning_effort_pass_through`。
- D-020 提議（S4 負責人是襄茗，待她確認）。

## 結果與數字

- `cook`：Cook 文章 337 篇可用、16 篇不可用（沒抓到 13、太短 2、重複 1）；實詞在我們詞彙表內：Cook 95.1%、我們 96.1%；軸偏移中位數 bias |0.41|、intensity |0.23| 個標準差。CKIP 在 CPU 上斷 337 篇花 28.8 分鐘（GPU 被 vLLM 佔用），整步 35 分鐘。
- `llm_labels`：
  - 我們的文章 185,257 篇全部有 `vote_ours.csv` 一列（S5 有分數者），其中 4 篇模型一直沒給強度（`failures.csv`）。分三次跑：每月 1,000 篇 69,834 篇 161.7 分鐘；`per_month: 100000` 再 114,101 篇 570.2 分鐘；`per_month: all` 補 1,268 篇 10.1 分鐘。平均每篇 0.14 到 0.30 秒（vLLM 單張 RTX 4090，48 個請求同時）。
  - 每篇平均 2.63 個框架，6.5% 沒有任何框架。框架比例：Economic 38%、Capacity_and_resources 37%、Health_and_safety 31%、Policy_prescription_and_evaluation 30%、Quality_of_life 26%、Security_and_defense 20%、Crime_and_punishment 20%、Public_opinion 19%、Political 12%、External_regulation_and_reputation 9%、Cultural_identity 9%、Legality 7%、Morality 3%、Fairness_and_equality 1%。
  - Cook 基準（cut-off 以 share 在 Cook train+dev 269 篇上擬合）：全部 337 篇 mean AUC 0.832、micro-F1 0.609（對 coder 1／2：0.584／0.575）；test 68 篇 AUC 0.826、F1 0.592。人工一致性（coder 1 對 coder 2）0.655。原型（棨翔 11/24 紀錄）：qwen AUC 0.846、F1 0.600；gemma-4-e4b 0.861、0.638；兩模型投票約 0.678。
  - 各框架在 Cook 的 F1：Economic 0.80、Security_and_defense 0.73、Policy_prescription 0.72、Health_and_safety 0.72、Crime_and_punishment 0.67、Cultural_identity 0.66、Capacity_and_resources 0.65、External_regulation 0.64、Public_opinion 0.52、Fairness 0.51、Legality 0.50、Quality_of_life 0.49、Morality 0.36、Political 0.32。
- 測試：`python -m pytest -q` 185 passed。
- 契約檢查：未跑。S4 的輸出仍是原型格式（`vote_*.csv`，框架用名稱），s4_frames_llm 契約待 D-017。

## 決定與理由

- 見 D-020。用 gpt-oss-20b 是為了與 S3 同模型；`reasoning_effort: low` 與 S3 相同。
- 全部文章：每月 1,000 篇是襄茗為了快速實驗的設定；後續實驗需要全部文章。`per_month` 設成很大的數字仍會少 1,265 篇，因為 `sample_by_month` 讓每家媒體同數量，某家當月文章少時其他家也被截到同數量（2025-12 CTi News 只有 5 篇，少 374 篇；2024-10 PTS 244 篇，少 164 篇；2021-12 ETtoday，少 45 篇），所以加了 `per_month: all`。
- `think: true`：gpt-oss 一定會推理，`think: false` 會在 prompt 後加 `/no_think` 且只給 400 tokens，可能還沒答就用完。`think: true` 用 `think_max_tokens`（設 4000）。

## 細節

- vLLM 0.32（`/home/PTS_project/eval/.venv`），模型從一般資料夾載入（`HF_HUB_OFFLINE=1`），`--max-model-len 8192 --max-num-seqs 64`，GPU1。
- 本機設定 `config.s4_gptoss.yaml`（不 commit）：`output_dir: output_qwen`（S5 的 Qwen 結果；`s1`、`s2`、`s3` 連到 `output/`），`llm_labels`：`api: openai`、`base_url: http://localhost:8011/v1`、`models: [{model: openai/gpt-oss-20b, think: true, reasoning_effort: low}]`、`think_max_tokens: 4000`、`think_timeout: 600`、`concurrency: 48`、`per_month: all`；`segmentation.device: -1`。
- 指令：`python -m steps.s4_frames.run cook --config config.s4_gptoss.yaml`，再 `python -m steps.s4_frames.run llm_labels --config config.s4_gptoss.yaml`；要先設 `HF_HOME` 指到已有 CKIP 模型的快取並 `HF_HUB_OFFLINE=1`。
- 輸出在 `output_qwen/s4/cook/`、`output_qwen/s4/llm_labels/`（`labels_*.csv`、`vote_*.csv`、`cutoffs.csv`、`benchmark.csv`、`check_sample.csv`、`cache/`）。

## 踩過的坑

- vLLM 的 `--default-chat-template-kwargs '{"reasoning_effort": "low"}'` 對 gpt-oss 無效：不帶參數的請求推理 1,421 tokens，帶 `low` 只有 25 tokens，所以改成用戶端每次帶上。
- HuggingFace 快取在 NFS 上：CKIP 從預設的 `~/.cache` 下載時 PermissionError；改用已有模型的快取並離線。
- `--limit` 只是試跑；第一次正式跑後有 18 篇「no strength」，重跑補回 17 篇；全部標完後剩 4 篇。

## 交接

- 下一步：S6（棨翔）可用 `vote_ours.csv` 的全部文章；要不要加 gemma-4-31B-it 投票（與 S3 完全一致）由襄茗決定。
- 交給誰／等誰：
  - 襄茗（S4 負責人）：確認 D-020；`config.yaml` 的 `llm_labels.models` 與 `per_month` 預設值是否改；`STATUS.md` 的 s4 列由她更新。
  - 彥勳：S4 契約（D-017）。
  - 棨翔：`tools/cook_collection/` 需要 `opencc-python-reimplemented`，可考慮寫進 `requirements.txt`。
- 需要誰先交什麼：無。

## 對規範文件的影響

- 《研究方法定稿》第 4 節：框架標注模型改為 gpt-oss-20b（reasoning low），範圍為全部文章；是否加第二個模型待定。

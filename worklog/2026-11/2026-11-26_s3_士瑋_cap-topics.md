---
date: 2026-11-26
member: 士瑋
ai: Claude Code (Opus)
step: s3
status: 完成
branch: s3/士瑋-cap-topics
commit: 未 commit
decisions: [D-020_s3-cap-two-models.md, D-017_contract-fields-s3-s4.md, D-007_all-topics.md]
---

# S3 交付 s3_topics_v1：186,327 篇，gpt-oss-20b 與 gemma-4-31B-it 標 CAP 主要議題，一致 70.6%

## 這次做了什麼

- 用兩個模型替 s2_articles_v2 的每篇文章標一個 CAP 主要議題（另加 0 = 無政策議題／其他），照契約產生 `s3_topics_v1`。
- 新增 `steps/s3_topics/cap.py`（呼叫 vLLM 的兩個模型、存答案、可續跑）與 `deliver.py`（組交付檔與給 S4 的 `topics.csv`），`run.py` 加 `cap`、`deliver`，`config.yaml` 加 `cap` 段落，類別定義放 `resources/cap/categories.json`。
- 新增 `tests/test_s3_cap.py`。D-020 定案。

## 結果與數字

- `output/s3/s3_topics_v1.jsonl`：186,327 篇，與 `s2_articles_v2` 一一對應。
  - 兩模型一致（`agree`）：131,582 篇（70.6%）；不一致者 `cap_code`、`cap_label` 為 null。
  - 無效答案：gpt-oss 28 篇（空白回應，或代碼不在清單，例如 "11"），gemma 0 篇。
  - 代碼 0 的比例：gpt-oss 32.9%、gemma 36.8%。
  - 一致者的分布：無政策議題／其他 52,413、法律與犯罪 15,378、健康 15,124、政府運作 7,149、國際事務 5,835、交通 4,509、國防 4,263、國內商業 3,655、環境 3,540、教育 2,732、勞動 2,674、總體經濟 2,506、對外貿易 2,160、農業 1,954、能源 1,765、住宅 1,717、科技 1,574、民權 1,035、社會福利 948、移民 541、公有土地 110。
  - 一致率依媒體：ettoday 73.6%、setn 72.9%、ltn 72.0%、tvbs 71.7%、ctinews 68.7%、pts 67.6%、cna 66.2%。依 split：train 71.3%、valid 69.9%、test 67.0%。
  - 最常見的不一致（gpt → gemma）：無政策 → 國內商業 3,753、交通 → 無政策 3,602、國防 → 國際事務 3,359、健康 → 無政策 2,900、無政策 → 政府運作 2,578、法律與犯罪 → 無政策 1,920。
- 契約檢查：`python -m common.check s3_topics output/s3/s3_topics_v1.jsonl` 全部通過；`deliver` 內另跑 `check_against_s2` 通過。
- 評估節點：`python -m steps.s7_eval.run E2` 寫入 `output/s7/runs/20261126_0952_E2.csv`：model_agreement 0.706（尚無門檻）。
- 測試：`python -m pytest -q` 184 passed。

## 決定與理由

- 見 D-020。重點：CAP codebook 頁面列出 20 個主要議題（頁面文字說 21 個，但只列出 20 個，沒有 11 與 23），全用；新聞有大量非政策內容，所以另加 0，避免模型把娛樂、體育硬塞進政策議題。
- `in_scope` 全部 true：研究範圍是全部主題（D-007），不再挑特定主題。`analysis_value` 留 null，不影響後續實驗。
- `article_id` 沿用 s2_articles 的（S2 產生），契約要求 S3 與 S2 一一對應。
- 一致才給 `cap_code`：兩個模型不同的地方多半是類別邊界本來就模糊（國防與國際事務、無政策與國內商業），留 null 讓下游自己決定要不要用單一模型的代碼。
- 沒選：用 S3 原型的自訂主題（不符合契約）；只用一個模型（無法估計標注的不確定性）。

## 細節

- 類別與 prompt：`steps/s3_topics/resources/cap/categories.json`；system prompt 在 `cap.system_prompt()`，使用者訊息為「標題：…\n\n內文：\n<清理後全文前 3,000 字>」，temperature 0。
- gpt-oss-20b：vLLM 0.32，RTX 4090 一張（後半段用 `--data-parallel-size 2` 兩張），`--max-model-len 8192 --max-num-seqs 64`，`reasoning_effort: low`，約 18 到 22 篇／秒，186,327 篇約 2.5 小時。
- gemma-4-31B-it：`google/gemma-4-31B-it-qat-w4a16-ct`（23.3 GB），vLLM `--tensor-parallel-size 2`（兩張 4090），`chat_template_kwargs: {enable_thinking: false}`，約 3.4 篇／秒，約 15 小時。
- 這次的答案在 repo 外用同一個 prompt 跑（2026-11-24 到 25，士瑋的機器 neveroom），再以網址對應成 s2_articles_v2 的 `article_id`，寫進 `output/s3/cap/labels_gptoss.jsonl`、`labels_gemma.jsonl`；兩者都 186,327 列，沒有缺漏。之後重跑用 `python -m steps.s3_topics.run cap`，會跳過已有答案的文章。

## 踩過的坑

- gemma-4 的 chat template 預設不思考，但送了 gpt-oss 用的 `reasoning_effort` 後，它每篇先寫 1,500 到 4,000 字推理，速度從 3.4 掉到 0.58 篇／秒；改成 `reasoning: none`（送 `enable_thinking: false`）。
- 模型先寫推理時，前面會出現示範的 `{"labels": [...]}`；改成取最後一個含 `labels` 的 JSON。
- 這台機器的 HuggingFace 快取在 NFS 上，唯讀 blob 會讓 vLLM 啟動時 PermissionError；改成把模型放在一般資料夾（或連結到快取的實體檔），加 `HF_HUB_OFFLINE=1` 啟動。

## 交接

- 下一步：S4（襄茗）可以讀 `output/s3/topics.csv` 的 `group`；S8 用 `cap_code` 或 `cap_label` 分議題。
- 交給誰／等誰：
  - 彥勳：D-017 的 S3 部分已照契約交付（D-020），S4 部分仍待定；協作規範第 3 節要寫回 D-020。
  - 襄茗：`topics.csv` 只有 `set=ours`，Cook 的文章沒有主題，會歸為 `other`。
- 需要誰先交什麼：無。

## 對規範文件的影響

- 《協作規範》第 3 節 s3_topics：類別來源（CAP codebook 頁面的 20 個主要議題，另加 0「無政策議題／其他」）、兩個模型的名稱與設定、`in_scope` 一律 true、`analysis_value` 暫為 null。
- 《研究方法定稿》第 3 節：主題分類改用 CAP 主要議題與雙模型。

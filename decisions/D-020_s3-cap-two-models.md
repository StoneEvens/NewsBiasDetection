---
id: D-020
title: S3 用兩個模型標 CAP 主要議題，照契約交付 s3_topics；in_scope 全部為 true，analysis_value 暫留空
status: 已定案
date: 2026-11-26
decided_by: 士瑋（S3 負責人）
steps: [s3, s4, s8]
---

# D-020 S3 用兩個模型標 CAP 主要議題，照契約交付 s3_topics；in_scope 全部為 true，analysis_value 暫留空

## 背景

- `common/contracts.py` 的 s3_topics 假設兩個模型的 CAP 代碼（`cap_code_gpt`、`cap_code_gemma`、`cap_code`、`agree`、`in_scope`、`analysis_value`）；原型（`topics.py`，每篇一個自訂主題）的輸出不符合，所以 D-017 卡住。
- 研究範圍已改為全部主題（D-007），`in_scope` 原本用來挑特定主題的新聞，現在不需要篩選。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 沿用原型的自訂主題 | S4 原型不用改 | 不符合契約，主題 codebook 本來就要換 |
| CAP 主要議題、兩個模型（選這個） | 符合契約；CAP 是比較政策議程的通用 codebook | 新聞有很多非政策內容，需要另加一類 |

## 決定

1. 類別：CAP codebook（https://www.comparativeagendas.net/codebook）的主要議題，不分子題。該頁列出 20 個主要議題（1 到 10、12 到 21，沒有 11；頁面文字寫 21 個，與列出的不一致；沒有 23 Culture）。另加代碼 0「無政策議題／其他」，給娛樂、體育、天氣、名人、一般意外等沒有政策或公共議題的新聞；0 不是 CAP 類別。定義在 `steps/s3_topics/resources/cap/categories.json`。
2. 模型（vLLM，OpenAI 相容 API，同一個 prompt、temperature 0）：
   - `cap_code_gpt`：openai/gpt-oss-20b，`reasoning_effort: low`
   - `cap_code_gemma`：google/gemma-4-31B-it（官方 QAT w4a16，`google/gemma-4-31B-it-qat-w4a16-ct`），thinking 關閉
3. 輸入：s2_articles 的標題與清理後全文前 3,000 字。每篇只給一個代碼，答案取最後一個 `{"labels": [...]}`。
4. `cap_code`：兩個模型一致時的代碼，否則 null；`cap_label` 是它的中文名稱；`agree` 為兩者相同且有效。
5. `in_scope`：一律 true（D-007）。`analysis_value`：null，暫不使用，不影響後續實驗。
6. `article_id`：與 s2_articles 相同（S2 產生），兩者一一對應。
7. 另產生 `output/s3/topics.csv`（原型格式：`set`、`doc_id`、`outlet`、`topic`、`group`），讓 S4 的 `llm_labels` 照舊分組統計；`group` 是 `cap_label`，不一致時為 `other`。

## 影響

- 程式：`steps/s3_topics/cap.py`、`deliver.py`（新增），`run.py`（`cap`、`deliver` 兩部分），`__init__.py`，`config.yaml` 的 `cap` 段落。原型 `topics.py` 保留（S4 用它的 `LMStudio`、`label_all`）。
- 下游步驟：S4 讀 `topics.csv` 的 `group`；S8 依 `cap_code` 或 `cap_label` 分議題比較。`in_scope_ids()` 回傳全部文章。
- D-017：S3 的部分以本決定照契約交付；S4 的部分仍待彥勳。
- 文件：協作規範第 3 節 s3_topics 的類別來源、代碼 0、`in_scope` 與 `analysis_value` 的現行用法，待更新（由彥勳寫回）。

> 2026-12-04：模型欄位的名稱（gpt／gemma）已由 D-024 取代，改依 config 的模型鍵命名；其餘不變。

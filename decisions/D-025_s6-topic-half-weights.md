---
id: D-025
title: S6 主題內 essence：兩個模型主題不一致的文章各給 1/2
status: 已定案
date: 2026-12-04
decided_by: 棨翔（S6 負責人）
steps: [s6]
---

# D-025 S6 主題內 essence：兩個模型主題不一致的文章各給 1/2

## 背景

D-010 的主題內 essence 需要每篇文章的主題群組。改用 S3 的 CAP 主題後（D-020），兩個模型不一致時 `cap_code` 為 null（士瑋的資料 29%，本機 33%）。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| null 當成一個群組 | 簡單 | 群組權重依大小（n1·n0/(n1+n0)）不依雜訊，最大的群組權重最高；它混了各種主題，把主題差異帶回 essence |
| 依兩個代碼的組合分群（例如 3|7） | 群組大致同質 | 群組很多又小 |
| 不一致的文章不進主題內 essence | 最乾淨 | 丟掉三成文章的主題資訊 |
| 兩個模型的主題各給 1/2 | 不丟資料；錯的標籤只佔一半權重 | 計算要改成加權 |

## 決定

1. 兩個模型一致：該主題權重 1。不一致：各自的主題各 1/2。只有一個模型給出有效代碼：該主題 1/2（仍算不一致）。兩個都無效：不進主題內 essence，其餘計算照用。
2. 群組人數、`min_group_side` 檢查、群組權重 n1·n0/(n1+n0)、blend 的 k 背後的變異數，都用權重加總。主題內 d（`within_topic_d`）用同樣的權重。
3. topic-only 基準線的特徵就是同一組權重。
4. Cook 的文章沿用原型的主題（`output/s4/cook/topics.csv`，Cook 拆分前暫定）；設計 C 的 topic-only 因此沒有共同欄位，結果不可解讀。

## 影響

- 程式：`steps/s6_frame_model/frames.py`（`topic_weights`、`group_matrix`、`Projection._topic_essence`、`cohens_d` 可加權、`within_topic_d`）。
- 下游步驟：無（模型檔格式不變）。
- 文件：方法定稿 S6 節（待更新）。

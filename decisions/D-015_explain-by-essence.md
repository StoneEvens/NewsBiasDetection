---
id: D-015
title: 文章解釋用 essence 排序，列前 20 條軸
status: 提議
date: 2026-11-24
decided_by: 棨翔（S6 負責人）
steps: [s6, s8]
---

# D-015 文章解釋用 essence 排序，列前 20 條軸

## 背景

每個框架要列出代表它的語意軸。可依偵測權重或依 essence 本身排序。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 依偵測權重 w = Σ⁻¹e | 與分數一致 | 權重受軸間相關影響，難讀 |
| 依 essence（採用） | 直接是有無框架的平均差，好讀 | 與預測的貢獻不同 |

## 決定

`frame_essence_top20.csv`：依 |essence| 排序前 20 條，標出是否已審閱。若太多軸看不懂（Morality、Fairness、Public opinion，部分 Political），改成只在審閱過的軸中排序。

## 影響

- 程式：`frames.py` 的 `essence_top()`、`explain_top: 20`
- 待做：`predict()` 的 contribution（E6b）

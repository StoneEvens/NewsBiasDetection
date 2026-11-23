---
id: D-005
title: 框架在程式與資料裡用名稱，不用代碼
status: 提議
date: 2026-11-24
decided_by: 棨翔（提議），彥勳確認
steps: [s4, s6, s7, s8]
---

# D-005 框架在程式與資料裡用名稱，不用代碼

## 背景

協作規範與 `common/contracts.py` 用 Policy Frames 代碼 1 到 15。原型全程用名稱（與 Cook et al. 2025 的標籤欄名相同，也是語言模型回答時的鍵），14 個框架，沒有 15（Other）。

## 選項

| 選項 | 優點 | 缺點 |
|---|---|---|
| 代碼 1 到 15（原規範） | 與 codebook 編號一致，欄位短 | 原型的模型答案快取、Cook 的標籤欄、所有輸出都要轉換 |
| 名稱（採用） | 可讀；與 Cook 資料集和語言模型的答案一致，不用轉換 | 與契約的 `frame_code` 不一致 |

## 決定

程式與資料用名稱，`common/frames.py` 新增 `FRAME_KEYS`（代碼對名稱）、`FRAME_NAMES`、`CODE_OF`，需要代碼時查表。

## 影響

- 程式：`common/frames.py`（已加）；`common/contracts.py` 的 `frame_codes_valid` 目前仍檢查代碼，S4 的交付檔過不了，見 D-017
- 下游：S6、S7、S8 用名稱
- 文件：協作規範第 3 節的 `frame_code`（待更新）

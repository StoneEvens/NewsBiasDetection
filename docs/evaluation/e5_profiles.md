# E5 框架樣貌的信度與區辨效度（原型，2026-12-06）

> **2026-12-17 更新**：S6 資料更新（最終模型 `ours_context`，字詞權重與修飾詞）後的新數字在 [s6_refresh_2026-12-17.md](s6_refresh_2026-12-17.md)；本文保留 12/6、12/7 的原型數字作對照，結論不變。

紀錄者：彥勳（Claude 協助）。程式：`steps/s7_eval/e5_checks.py`（計算）、`steps/s7_eval/e5_io.py`（讀資料與命令列）；測試：`steps/s7_eval/test_e5_native.py`、`tests/test_e5_matches_s6.py`。工作紀錄：`worklog/2026-12/2026-12-06_all_彥勳_e5-prototype.md`。
這份是原型結果，評估對象是 `output/s6/` 的 S6 原型（Plan D 之前）。正式 E5 要用 Plan D 資料重跑，並由建幃接進 `NODES["E5"]`。

## 1. 要回答的問題

E5（方法定稿第 7 節）檢查每個框架在 microframe 上的樣貌（essence）是否可以拿來代表這個框架。這次只回答其中兩件事：

| 面向 | 問題 | 對應的效度概念 |
|---|---|---|
| 信度 | 換一批文章重新估計，框架的 essence 會不會變？ | 測量穩定性 |
| 區辨效度 | 不同框架的 essence 是否夠不同，不會兩個框架長得一樣？ | discriminant validity |

「人看了合理」（表面效度）由 `profile_check.csv` 人工判讀負責；「能不能標對文章」（效標效度）由 E6a 負責。三者合起來才是 E5 與 E6 的完整效度論證，報告裡不要只用「效度」一詞概括這次的檢查。

## 2. 方法

### 2.1 essence

與 S6 最終模型同一個算法（`steps.s6_frame_model.frames.Projection`；因為步驟之間不能 import 對方內部模組，`e5_checks.py` 另寫一份，`tests/test_e5_matches_s6.py` 檢查兩份在 today、within_topic、blend 下結果相同）：每條軸的分數先標準化，essence 是「有這個框架的文章」減「沒有的文章」的平均差，結果是 14 個框架 × 軸的矩陣。這次對齊 `output/s6/info.json` 的設定：`essence: today`（不控制主題）、全部 1,023 軸、`min_articles` 5。

驗證：E5 算出的 Cook essence 與 `output/s6/models/cook_coders.npz` 的 `essence` 最大差 8.9e-16，標籤逐篇相同；news 的 185,252 篇標籤與 `pooled.npz` 第 338 列之後逐篇相同，框架兩兩相似度與 `pooled` 的 essence 算出的相關 1.00。

### 2.2 信度指標（每個框架）

| 指標 | 算法 | 說明 |
|---|---|---|
| `boot_cos_median`、`boot_cos_p05` | 有放回重抽文章，重算 essence，與全樣本 essence 的 cosine 的中位數與 5 百分位 | 重抽樣本與全樣本約重疊 63%，會偏樂觀 |
| `split_half_cos`、`split_half_sb` | 隨機對半，兩半各自估 essence 的 cosine（重複 20 次取中位數），再以 Spearman-Brown 校正到全樣本長度 | 兩半不共用文章，較保守，**以此為主** |
| `top10_jaccard_mean` | 重抽後 \|essence\| 最大 10 條軸與全樣本的重疊 | 看最強的軸是否穩定 |

### 2.3 區辨效度指標

| 指標 | 算法 | 說明 |
|---|---|---|
| `essence_cos` | 兩個框架 essence 的 cosine | 越接近 1 越像 |
| `gap` | 自己的 `boot_cos_median` 減與最像框架的 `essence_cos` | 自己像自己比像別人多多少，**主要判準** |
| `identify_rate` | 重抽後的 essence 最像自己全樣本 essence 的比例 | 太寬鬆，只當輔助 |
| `label_phi` | 兩個框架標籤共現的 phi 相關 | essence 是平均差，常一起標的框架本來就會像 |
| `partial_cos` | 把 Z 對全部框架標籤做多元迴歸，用係數算 cosine | 控制共現後仍像，才代表 microframe 分不開 |

### 2.4 建議門檻（未定案，請建幃與棨翔確認）

- 信度：`split_half_sb` 0.8 以上為主，`boot_cos_median` 0.9 以上為輔。
- 區辨：`gap` 0.1 以上；`essence_cos` 高但 `partial_cos` 明顯下降的，記為共現造成，不算未通過。

### 2.5 模擬測試

- 刻意造一對相近的框架：`gap` 0.07 被抓出，但 `identify_rate` 仍是 1.0，所以不用它當判準。
- 純雜訊的假矩陣（185,257 × 1,023）：bootstrap cosine 約 0.70，對半信度約 0。這是信度數字的比較基準。

## 3. 資料

| 資料集 | 篇數 | 標籤 | 輸出 |
|---|---|---|---|
| Cook | 337 | 兩位標注者的最終標籤（人工） | `output/e5/cook_all_today/`（bootstrap 500） |
| news | 185,252 | 兩個模型投票的 `frames_all`（`s4_frames_llm_v2`） | `output/e5/news_all_today_all_full/`（bootstrap 100） |

資料來源是 2026-12-03 共用資料包（複製到 repo 的 `output/`）。另外跑了敏感度版本：`cook_A`（blend、設計 A 的 113 軸）、`cook_all`（blend、1,023 軸）、`news_B`（blend、設計 B 的 1,000 軸、train 抽 10,916 篇），只當參考。

## 4. 結果

### 4.1 信度

| | Cook | news |
|---|---|---|
| `boot_cos_median`（14 框架中位數） | 0.975 | 0.9999 |
| `split_half_sb`（中位數） | 0.943 | 0.9999 |
| 最弱 | Legality：`split_half_sb` 0.61、`boot_cos_median` 0.88 | Cultural_identity 0.9998 |
| 未達 0.8 | Legality | 無 |

新聞的數字遠高於雜訊基準（對半約 0），代表 essence 是資料中一致的差異，不是抽樣雜訊；換一批文章，框架在 microframe 上的樣貌幾乎不變，符合預期。

### 4.2 區辨效度

框架兩兩相似度最高的幾對：

| 框架對 | Cook `essence_cos` | Cook `partial_cos` | news `essence_cos` | news `partial_cos` | news `label_phi` |
|---|---|---|---|---|---|
| **Fairness 對 Policy** | **0.90**（gap 0.05） | 0.74 | 0.76 | **0.71** | 0.19 |
| **Capacity 對 Policy** | 0.31 | | **0.86**（gap 0.14） | 0.62 | 0.35 |
| External_regulation 對 Security | | | 0.81 | 0.41 | 0.39 |
| Capacity 對 Economic | 0.85（gap 0.10） | 0.36 | 0.76 | 0.46 | 0.21 |
| Crime 對 Legality | | | 0.72 | 0.29 | 0.43 |

- news 的 14 個框架 `gap` 都在 0.14 以上，全部通過；Cook 有 Fairness 對 Policy 未過，Capacity 對 Economic 在邊界。
- External_regulation 對 Security、Capacity 對 Economic、Crime 對 Legality 控制共現後都降到 0.5 以下，屬於共現造成。
- 需要處理的是兩對：**Fairness 對 Policy**（兩個資料集都高，控制後仍高）與 **Capacity 對 Policy**（news 最高，控制後 0.62）。
- 兩個資料集「哪些框架彼此相像」的結構相關 0.44。

## 5. 兩對高相似的可能原因（檢查軸之後）

### 5.1 共同的「官方、制度性語氣」方向

把 14 個框架的 essence 做主成分分析，第一主成分占 37.5% 的變異。一端是 External_regulation（-0.91）、Policy（-0.86）、Capacity（-0.84）、Economic（-0.73）、Security（-0.68）、Political（-0.57）、Fairness（-0.55）；另一端是 Public_opinion（0.66）、Morality（0.54）、Quality_of_life（0.54）。權重大的軸是 `人民|政府`、`挑撥|調停`、`嘖有煩言|毫無異議`、`依舊|改革`、`攻擊|防衛`。

這條方向比較像「官方、政府、制度性的報導語氣」對「民間、衝突、情緒性的報導語氣」，是報導文體的差異，不是某一個框架特有的內容。所有偏政府端的框架都會在這條方向上相像，Policy 又是最典型的一個。

### 5.2 相似度分散在大量通用軸上，不是少數軸重疊

- 兩對的相似度，前 50 條軸只貢獻約兩成（Fairness 對 Policy 21%、Capacity 對 Policy 19%）；1,023 條軸裡有 79% 到 84% 方向相同。
- Fairness 與 Policy 各自 essence 最強的 20 條軸只重疊 1 條（`幫忙|扯後腿`）。
- 貢獻最大的軸都是一般語言的反義詞，例如 `瞬間|長期`、`協力同心|明爭暗鬥`、`撤軍|進軍`、`公轉|自轉`、`璧還|贈送`，跟公平、資源、政策本身沒有直接關係。

### 5.3 軸表缺少這幾個框架的專屬維度

- 1,023 條軸中，956 條來自教育部反義詞典（`moe_antonyms`），67 條來自 FrameAxis 的 WordNet 軸，以一般語言與成語為主。
- 公平相關的軸只有 `正義|邪惡`、`剝削者|勞動者` 兩條，沒有公平對不公、平等對歧視、特權對平權。
- 資源相關的軸只有 `缺乏|足夠` 與幾條貧富軸（`富有|清寒`、`富裕|拮据`），沒有短缺對充足、人力、預算、經費。
- 政策相關的只有 `依舊|改革`、`循規蹈矩|沒法沒天` 等少數幾條。

沒有專屬維度時，Fairness 與 Capacity 只能靠 5.1 那條共同的制度性語氣來描述，自然會和 Policy 接近。

### 5.4 各自的補充原因

- **Fairness 對 Policy**：codebook（Boydstun et al. 2020）定義上並不相近，「Troubleshooting Related Frames」也沒有把這一對列為易混淆組合；但 Fairness 的例子多是政策或法律下的資源分配是否公平，常出現在討論政策的文章裡。Cook 的 XLM-R 在 Fairness 的 F1 有 0.83（測試集只有 7 篇），代表文字上分得出來，問題比較在我們的軸。這一對在人工與模型標籤上都高，是結構性的。
- **Capacity 對 Policy**：Cook 只有 0.31，news 卻有 0.86，標籤共現 phi 也偏高（0.35）。差別出在 news 的標籤來自模型。可能的原因是模型把政府提出資源與措施的報導（例如補助、增加人力、擴充設施）同時標為 Capacity 與 Policy，加上台灣新聞大量的政府新聞稿語氣，兩者的文章來源重疊。這需要用 S4b 的人工 gold set 驗證，不能只看 E5。

## 6. 需要注意的地方

1. **信度的天花板**：篇數夠多時，任何一致的差異都會很穩定。news 的高信度證明訊號存在，但無法比較哪個框架描述得好；框架之間的信度差異要看 Cook。
2. **穩定不等於正確**：`today` 的 essence 包含主題差異，主題差異本身也很穩定，所以信度之外必須看區辨效度、人工判讀與 E6a。blend（控制主題）可降低共現與主題造成的相似，例如 Capacity 對 Economic 在 Cook（同為 1,023 軸）從 0.85 降到 0.70。
3. **Cook 樣本小**：Fairness 39 篇、Morality 32 篇，數字的不確定性大。
4. **news 的標籤是模型標的**：news 的相似結構可能反映模型的標注習慣（見 5.4），解讀時要和 Cook 對照。
5. **測試集規則**：這次是描述，沒有拿結果調整方法。之後如果依 E5 合併框架、刪軸或加軸，只能用 train 的文章判斷（AGENTS 硬規則）。
6. **還不是正式結果**：對象是 Plan D 之前的 S6 原型；Plan D 的 Cook 是 274 篇、news 是 S6 用的樣本，正式 E5 要重跑。
7. **程式介面**：`e5_checks.py` 另寫了一份 essence，沒有 import S6 內部模組；S6 若改 essence 的算法，`tests/test_e5_matches_s6.py` 會失敗，提醒這裡跟著改。長期較好的做法是請棨翔把 essence 開成 S6 公開函式。`nodes.py` 的 `e5_profiles_representative` 與 `run.py` 尚未接線，由建幃決定。

## 7. 建議的下一步

- 請棨翔在 S5 的 `axis_decisions.csv` 補公平相關（例如 `公平|不公`、`平等|歧視`、`特權|平權`）與資源相關（例如 `短缺|充足`、`缺工|足額`）的軸，用 train 的文章重跑 E5，看兩對的 `gap` 是否變大。
- 考慮在比較框架時移除 5.1 那條共同方向（例如減掉第一主成分）再看相似度，判斷有多少相似只是報導語氣。
- 用 S4b 的人工 gold set 檢查模型是否常把 Capacity 與 Policy 同時標上。
- 建幃定案門檻後接進 `NODES["E5"]`。

## 8. 重現

在 repo 根目錄、`output/` 放共用資料包與 S6 原型輸出：

```
python -m steps.s7_eval.e5_io --pack output --dataset cook --axes all --essence today --boot 500
python -m steps.s7_eval.e5_io --pack output --dataset news --axes all --essence today --n 0 --split all --boot 100
```

Plan D 交付檔（不給 `--pack`）：`python -m steps.s7_eval.e5_io --dataset cook` 或 `--dataset news`，只用各步驟公開的 `load_*`，設定讀 `config.yaml` 的 `frames` 段，結果寫到 `<NBD_DATA>/<資料集>/s7/e5/`；尚未在正式資料上試跑。

news 全量約需 5GB 記憶體。隨機 seed 42。

## 參考

- Boydstun, A. E. et al. (2020). Policy Frames Codebook，第 8、19 到 24 頁（`Reference/01_PDFs/Boydstun_2020_PolicyFramesCodebook.pdf`）
- Cook et al. (2025). Chinese News Framing，Table 6（`Reference/01_PDFs/Cook_2025_ChineseNewsFraming.pdf`）

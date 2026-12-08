# S8 小型測試：用 Codebook 挑出的框架解釋軸（frame axes v0）

2026-12-08 · 彥勳（S8）

## 0. 這個測試在做什麼、不做什麼

- **範圍：** 只用在「理解框架」與「單篇新聞分析」（解釋層）。系統性分析（各媒體框架分布）照用 S6 的預測，不需要這組軸。
- **不動：** S5 的 1,023 條軸、S6 的模型與 F1、任何上游輸出。腳本只讀 `output/`，只寫 `output/s8/yanxun/frame_axes/`。
- **問題：** 依 Policy Frames Codebook 挑出的 74 條軸，是否比「從 1,023 條軸依 |essence| 排前幾名」更對得上框架、也更讀得懂？

## 1. 怎麼挑軸

1. 讀 Codebook（Boydstun et al. 的 Policy Frames Codebook，Drive／Reference）每個框架的定義，拆成 3～7 個子概念。例：Economic → 景氣、盈虧、貧富、價格、就業。
2. 每個子概念先在教育部反義詞（M）找一對。找到的話，再看 Kwak 的 168 條（K，`axes_zh.csv`）有沒有同一對，有就標 M+K。
3. 教育部沒有、Kwak 有：用 K。兩邊都沒有：依 Codebook 補（S），目前只有 2 條（歧視|平權、抗議|擁戴），報告裡要寫明是人工補的。
4. 每極用「/」列 2～5 個同義詞（SemAxis 多詞極點的做法），軸向量 = 右極詞向量平均 − 左極詞向量平均，再單位化。和 S5 的做法相同。

來源統計：M+K 39 條、M 27 條、K 6 條、S 2 條，共 74 條。

## 2. 每個框架的軸

| 框架 | 條數 | 子概念：左極｜右極（來源） |
|---|---|---|
| Economic | 5 | 景氣：蕭條|繁榮（M）；盈虧：虧損|獲利（M+K）；貧富：貧困|富裕（M+K）；價格：下跌|上漲（M+K）；就業與產出：失業|就業（M+K） |
| Capacity_and_resources | 3 | 資源多寡：短缺|充足（M+K）；執行能力：無能|能幹（M+K）；規模增減：裁減|擴充（M） |
| Morality | 7 | 道德：不道德|道德（K）；善惡：邪惡|善良（M+K）；誠信：欺騙|誠實（M+K）；公私心：自私|無私（M）；責任：不負責任|負責（M+K）；榮辱：恥辱|光榮（M）；宗教：瀆神|敬神（M+K） |
| Fairness_and_equality | 5 | 公正：偏袒|公正（M+K）；平等：不等|相等（M+K）；分配與包容：獨吞|分享（M+K）；強弱：欺壓|善待（M）；歧視與平反：歧視|平權（S） |
| Legality_Constitutionality_and_jurisprudence | 5 | 合法性：違法|合法（M+K）；訴訟結果：敗訴|勝訴（M）；權利與限制：限制|自由（M+K）；管轄權限：地方|中央（M）；授權與正當性：未經授權|授權（K） |
| Crime_and_punishment | 5 | 執法：釋放|監禁（M）；懲處輕重：寬恕|嚴懲（M+K）；守法與犯罪：違法亂紀|安分守紀（M）；貪腐：貪汙|廉潔（M）；罪責：無辜|有罪（M+K） |
| Security_and_defense | 6 | 戰爭與和平：戰爭|和平（M+K）；攻防：進攻|防衛（M+K）；安危：危險|安全（M+K）；敵我：敵國|友邦（M+K）；軍民：民用|軍用（M+K）；防範：毫不為備|嚴陣以待（M） |
| Health_and_safety | 6 | 健康疾病：虛弱|健康（M+K）；醫療品質：庸醫|良醫（M）；傷亡：重傷|輕傷（M+K）；衛生：骯髒|乾淨（M+K）；心理：憂鬱|開朗（M）；有害：有害|無害（K） |
| Quality_of_life | 5 | 幸福：痛苦|幸福（M+K）；便利：不便|便利（M）；安居：流離失所|安居樂業（M）；生活負擔：辛苦|輕鬆（M）；滿意：不滿|滿意（K） |
| Cultural_identity | 5 | 傳統與現代：傳統|現代（M+K）；我群他群：外國|本國（M+K）；融合分歧：分歧|融合（M）；本土與舶來：舶來|國產（M）；文明：野蠻|文明（M+K） |
| Public_opinion | 5 | 支持反對：反對|贊成（M+K）；民心向背：眾叛親離|眾望所歸（M）；共識分歧：眾說紛紜|眾口一詞（M）；多寡：少數|多數（M+K）；抗議與擁戴：抗議|擁戴（S） |
| Political | 5 | 執政在野：在野|執政（M）；合作對立：對立|合作（M+K）；黨派：黨派|超黨派（K）；政治體制：獨裁|民主（M+K）；左右：左派|右派（M+K） |
| Policy_prescription_and_evaluation | 6 | 政策成效：無效|有效（M+K）；改革：依舊|改革（M）；制度存廢：廢止|建立（M）；治標治本：治標|治本（M）；可行性：不行|可行（M+K）；管制寬緊：緊縮|放寬（M） |
| External_regulation_and_reputation | 6 | 外交關係：斷交|建交（M）；國際貿易：入超|出超（M+K）；開放孤立：閉關自守|門戶開放（M+K）；國內國際：國內|國際（M+K）；國際聲譽：丟臉|爭光（M）；友好敵對：敵對|友好（K） |
Capacity 只有 3 條，是 Codebook 定義最窄、教育部對應詞最少的框架；跑完如果 recovered 失敗，優先補這裡。

## 3. 怎麼跑

在 repo 根目錄：

```bash
python -m steps.s8_analysis.yanxun.frame_axes_test          # 只用已有向量的極點詞
python -m steps.s8_analysis.yanxun.frame_axes_test --embed  # 先補算缺向量的極點詞（會載入 Qwen）
```

先跑不加 `--embed` 的版本，看 `word_coverage.csv` 裡 `has_vector=False` 的詞多不多。多的話再加 `--embed`。

## 4. 每個數字怎麼算

記號：文章 d、軸 a、框架 f。

**(1) 文章在軸上的分數（bias，與 S5 相同）**

bias(d, a) = Σ_w n(d,w) · cos(w, a) ÷ Σ_w n(d,w)，w 是文章裡在詞表中的詞，n 是出現次數。

**(2) 標準化（用 train）**

z(d, a) = (bias(d, a) − train 平均) ÷ train 標準差。test 也用 train 的平均和標準差。

**(3) essence**

essence(f, a) = 有框架 f 的文章的 z 平均 − 沒有框架 f 的文章的 z 平均。

正值表示框架 f 的文章偏向右極，負值偏向左極。單位是「幾個標準差」。

*例（數字為示意）：* 「戰爭|和平」軸上，Security 文章平均 z = −0.40，非 Security 文章平均 z = +0.05，essence = −0.45，表示 Security 文章偏向「戰爭」那一極，差距約 0.45 個標準差。

**(4) 每條軸的檢查（`axis_checks.csv`）**

| 欄位 | 算法 | 怎麼讀 |
|---|---|---|
| own_abs | \|essence(自己的框架, a)\|，train、LLM 標籤 | 越大越好 |
| own_rank | 14 個框架裡，\|essence\| 比自己框架大的有幾個 + 1 | 1 = 這條軸最能區分的就是自己的框架 |
| best_frame | \|essence\| 最大的框架 | 不是自己的框架時，看看是不是軸挑錯了 |
| pct_vs_current | 現有 1,023 條軸裡，在自己框架上 \|essence\| ≥ own_abs 的比例 | 0.05 = 這條軸贏過現有 95% 的軸 |
| test_same_sign | test 上重算的 essence 與 train 同號 | 穩定性 |
| faithful_same_sign | 用 S6 預測（P）算的 essence 與用 LLM 標籤（L）算的同號（都在 test） | 這條軸解釋的是不是模型真正看到的差異 |
| toward | essence > 0 取右極詞，否則左極詞 | 框架偏向哪一極 |

*例：* Security 有 6 條軸，其中「戰爭|和平」own_abs = 0.45。如果 1,023 條現有軸裡有 31 條在 Security 上 \|essence\| ≥ 0.45，pct_vs_current = 31 / 1023 = 0.030。

**(5) 框架層級（`frame_summary.csv`）**

- recovered：對框架 f 自己的軸，算每個框架的平均 \|essence\|（14 個數）。最大的那個是 f，就算 recovered。
- share_own_rank1：f 的軸裡 own_rank = 1 的比例。
- median_pct_vs_current：f 的軸的 pct_vs_current 中位數。
- share_test_same_sign、share_faithful：對應欄位為 True 的比例。

**(6) 單篇解釋（`article_axes.csv`，test 文章）**

對每篇 test 文章，S6 預測有的每個框架，從該框架的軸裡挑 \|z(d, a)\| 最大的 3 條，列出 z、偏向的極（toward）、以及 agrees_with_frame（這篇偏的方向與該框架 essence 同號）。

*讀法：* 一篇被預測為 Crime 的文章，「寬恕|嚴懲」z = +1.8、agrees_with_frame = True，可以寫成「這篇用詞比平均文章偏向『嚴懲』約 1.8 個標準差，和 Crime 框架整體的方向一致」。

## 5. 怎麼判斷這組軸算不算成功

建議門檻（v0，可以討論）：

- 14 個框架裡至少 11 個 recovered。
- 中位 pct_vs_current ≤ 0.10（贏過現有九成的軸）。
- share_test_same_sign ≥ 0.8、share_faithful ≥ 0.8。
- `frame_compare.csv` 人工看：框架軸的前 5 條，讀得懂的比例高於現有前 5 條（用 12/1 的 0/1/2 評分）。

沒過的框架，回到第 1 節補子概念或換極點詞，存成 v1。

## 6. 補軸的來源（給 v1 用）

| 來源 | 能補什麼 | 連結 |
|---|---|---|
| C-MFD 中文道德基礎詞典 | Morality、Fairness 的詞與極性 | https://aup-online.com/content/journals/10.5117/CCR2023.2.10.CHEN |
| 中文詞彙網路 Chinese WordNet | 極點同義詞擴充、反義關係 | https://lope.linguistics.ntu.edu.tw/cwn2 ／ https://github.com/lopentu/CwnGraph |
| Field et al. 2018（框架詞典，PMI） | 從標註語料算每個框架的特徵詞，再找反義詞配對 | https://aclanthology.org/D18-1393/ |
| Roy & Goldwasser 2020（子框架） | 子概念拆法 | https://aclanthology.org/2020.acl-main.763.pdf |
| 道德基礎微博語料 | 中文道德詞的實際用法 | https://aclanthology.org/2024.nlp4science-1.13 |

語料 PMI 的做法可以補當代詞（例如「通膨」「詐騙」），但訓練語料年數短，詞會偏向近年議題。建議只用來擴充極點同義詞，不用來產生新的軸。

## 7. 限制

- 這是事後解釋（post-hoc），不是 S6 判斷時用的特徵。faithful_same_sign 只能說明方向一致，不能說明模型「因為」這條軸才判斷。
- 子概念與極點詞是一個人挑的，還沒有第二位評分者。報告前最好請一位組員獨立看一次 `frame_axes_v0.csv`。
- 這份腳本還沒在真實資料上跑過（遠端讀不到 `output/`），第一次跑如果出錯，把錯誤訊息貼回 thread。

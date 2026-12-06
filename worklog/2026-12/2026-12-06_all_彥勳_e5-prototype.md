---
date: 2026-12-06
member: 彥勳
ai: Claude（claude.ai，Opus 5.5），透過桌面 app 讀寫本機檔案
step: all
status: 進行中
branch: s7/彥勳-e5-prototype
commit: 未 commit
decisions: []
---

# E5 原型：框架 essence 在 microframe 上的信度與區辨效度，Cook 與 news 都跑完

## 這次做了什麼

- 定義 E5 要檢查的兩件事：信度（重抽文章後，每個框架的 essence 是否穩定）與區辨效度（不同框架的 essence 是否夠不同）。對應 `steps/s7_eval/nodes.py` 的 `e5_profiles_representative` 說明「輪廓穩定、彼此可區分」；「人看了合理」仍由 `profile_check.csv` 人工判讀負責，這次沒做。
- 程式放在 `steps/s7_eval/`（19:30 依使用者要求由 `tools/e5_prototype/` 搬過來）：`e5_checks.py`（計算）、`e5_io.py`（讀資料與命令列）、`test_e5_native.py`；另加 `tests/test_e5_matches_s6.py`。`steps/s7_eval/README.md` 加一節 E5。沒有改 `nodes.py`、`run.py`。
- 方法、結果與注意事項：`docs/evaluation/e5_profiles.md`。
- 用 2026-12-03 共用資料包（複製到 repo 的 `output/`，扁平結構）跑 Cook 與 news，結果寫在 `output/e5/`。

## 結果與數字

輸出：`output/e5/cook_A/`、`output/e5/cook_all/`、`output/e5/news_B/`，各有 `e5_frames.csv`（逐框架）、`e5_similarity.csv`（框架兩兩）、`e5_summary.json`。

**Cook**（337 篇、兩位標注者最終標籤、設計 A 的 113 軸、bootstrap 500 次）

- 信度：bootstrap cosine 中位數 0.958；對半信度（Spearman-Brown 校正）中位數 0.933。
- 偏弱：`Legality_Constitutionality_and_jurisprudence` 對半校正後 0.54（bootstrap 0.88，75 篇）；`Quality_of_life` 對半校正後 0.82（bootstrap 0.84）。
- 區辨：`Fairness_and_equality` 與 `Policy_prescription_and_evaluation` essence cosine 0.93，gap 0.03（幾乎分不開），控制其他框架標籤後仍 0.74，標籤 phi 0.22。其他 13 個框架 gap 都在 0.19 以上；框架間平均 cosine -0.07。
- 全部 1,023 軸結論相同（`cook_all`）。

**news**（資料包的 `s4_frames_llm_v2` 中 split=train 隨機抽 10,916 篇，seed 42；兩模型投票 `frames_all`；設計 B 的 1,000 軸；bootstrap 200 次）

- 信度：bootstrap cosine 中位數 0.997，最低 `Fairness_and_equality` 0.992；對半校正後中位數 0.995。篇數多，抽樣穩定度接近上限。
- 區辨：最像的一對是 `Morality` 與 `Public_opinion`（0.80，gap 0.19），其次 `Fairness_and_equality` 與 `Legality`（0.77）、`External_regulation` 與 `Policy_prescription`（0.75）。14 個框架 gap 都在 0.19 以上，identify_rate 全部 1.0。
- Cook 分不開的 `Fairness` 與 `Policy`，在 news 只有 0.66。
- 兩個資料集「哪些框架彼此相像」的結構相關 0.47（91 對框架的 essence cosine）。

建議門檻（未定案，請建幃與棨翔確認）：信度以對半校正後 0.8 以上為主、bootstrap cosine 0.9 以上為輔；區辨 gap 0.1 以上。照此 Cook 有 `Legality`、`Quality_of_life`（信度）與 `Fairness` 對 `Policy`（區辨）未過；news 全部通過。

`pytest`：在雲端的 repo 副本跑 `steps/s7_eval/test_e5_native.py`、`tests/test_e5_matches_s6.py`、`tests/test_contracts.py`，27 項全部通過（含跨步驟 import 檢查）；完整 `python -m pytest -q` 需在本機跑。搬移後用新模組重跑 Cook（today、全部軸），逐框架數字與先前完全相同。沒有交付檔，沒跑契約檢查。

**補充（18:50）：對齊 `output/s6/` 原型**

`output/s6/info.json` 是 Plan D 之前的原型：Cook 337 篇加 ours 185,252 篇、`essence: today`、三個設計都用全部 1,023 軸，最終模型 `pooled` 與 `cook_coders`。腳本加 `--essence` 選項後，以 `today` 加全部軸算出的 Cook essence 與 `models/cook_coders.npz` 的 `essence` 最大差 8.9e-16，標籤逐篇相同，確認 E5 與 S6 用同一個算法。

- Cook 對齊版（`output/e5/cook_all_today/`，bootstrap 500）：信度 bootstrap 中位數 0.975、對半校正後 0.943；最弱仍是 `Legality`（對半校正 0.61）。區辨未過 gap 0.1 的有 `Fairness` 對 `Policy`（0.90，gap 0.05）與 `Capacity_and_resources` 對 `Economic`（0.85，gap 0.10）。
- `Capacity` 對 `Economic` 在 blend 版只有 0.74，控制標籤後 0.36：today 版相似主要來自主題與共現，blend 的主題控制讓兩者分得開。
- news 對齊版（`output/e5/news_all_today_all_full/`，185,252 篇全量、today、全部軸、bootstrap 100，本機執行）：`python -m steps.s7_eval.e5_io --pack output --dataset news --axes all --essence today --n 0 --split all --boot 100`。已確認這 185,252 篇的標籤與 `models/pooled.npz` 第 338 列之後逐篇相同；框架兩兩相似度與 `pooled` 模型 essence 算出的相關 1.00。
  - 信度：bootstrap 與對半校正後都在 0.9995 以上，篇數太多，抽樣穩定度在上限，信度證據要看 Cook。
  - 區辨：14 個框架 gap 都在 0.14 以上，全部通過 0.1。最像的是 `Capacity` 對 `Policy`（0.86，控制後 0.62）、`External_regulation` 對 `Security`（0.81，控制後 0.41）、`Capacity` 對 `Economic`（0.76，控制後 0.46）、`Fairness` 對 `Policy`（0.76，控制後 0.71）。
  - `Fairness` 對 `Policy` 在 Cook（人工標籤，0.90，控制後 0.74）與 news（模型標籤）控制後都還很像，是兩個資料集共同的弱點；其他高相似多半在控制共現後下降。
  - 兩個資料集框架兩兩相似度的結構相關 0.44。
- 以全量版為準；先前 `output/e5/news_B/`（抽 10,916 篇、blend、1,000 軸）設定與這份 S6 不一致，只當參考。

**補充（19:10）：Fairness 對 Policy 與 Capacity 對 Policy 的原因**

完整方法、結果與注意事項整理在 `docs/evaluation/e5_profiles.md`。重點：

- codebook（Boydstun et al. 2020）定義上 Fairness 與 Policy 不相近，「Troubleshooting Related Frames」也沒列這一對；Cook 的 XLM-R 在 Fairness 的 F1 有 0.83，文字上分得出來。
- 14 個框架 essence 的第一主成分占 37.5%，是「官方、制度性語氣」對「民間、衝突語氣」（`人民|政府`、`挑撥|調停`、`依舊|改革`），Policy、Capacity、External_regulation、Economic 都在同一端。
- 兩對的相似度分散在大量通用軸上：前 50 條軸只貢獻約兩成，79% 到 84% 的軸方向相同；Fairness 與 Policy 最強的 20 條軸只重疊 1 條。
- 軸表 956 條來自教育部反義詞典，公平相關只有 `正義|邪惡`、`剝削者|勞動者`，資源相關只有 `缺乏|足夠` 與幾條貧富軸。缺專屬維度，兩個框架只能靠共同的制度性語氣描述。
- Capacity 對 Policy 在 Cook 只有 0.31、news 0.86，可能是模型標籤把政府資源與措施的報導同時標兩個框架，需用 S4b 人工 gold set 驗證。
- 先前說 news 信度「沒有參考價值」不準確：與雜訊基準（對半約 0）相比，0.9998 代表樣貌穩定、是真實訊號，只是無法比較框架之間的優劣。

## 決定與理由

- **essence 算法**：與 `steps.s6_frame_model.frames.Projection` 相同（today、within_topic、blend），只略過 Ledoit-Wolf（essence 用不到）。放進 `steps/s7_eval/` 後不能 import S6 內部模組，所以在 `e5_checks.py` 另寫一份，用 `tests/test_e5_matches_s6.py` 檢查兩份一致（誤差 1e-10 內）。沒選的做法：改 S6 的 `__init__.py` 開公開函式（是棨翔的資料夾），或 `from steps.s6_frame_model import frames`（能躲過測試的正規式，但違反規則的本意）。
- **相似度用 cosine**：信度與區辨用同一個尺度，保留 essence 的正負方向。
- **加對半信度**：bootstrap 樣本與全樣本約重疊 63%，會偏樂觀。用純雜訊的假矩陣測試時，bootstrap cosine 仍有約 0.70，對半信度接近 0，所以報告以對半為主。
- **附標籤共現 phi 與控制後相似度**：essence 是有框架減沒框架的平均差，常一起出現的框架 essence 本來就會像；控制後仍像才代表 microframe 分不開。
- **`identify_rate` 只當輔助**：模擬測試中刻意做成相近的一對框架（gap 0.07）identify_rate 仍是 100%，太寬鬆。
- **news 只用 train**：硬規則要求調整方法只用 train/valid；E5 若之後用來合併框架或刪軸，不能看 test。Cook 這次用了全部 337 篇，只描述沒有調整。

## 細節

- Cook：`python -m steps.s7_eval.e5_io --pack output --dataset cook --boot 500`（`--axes all` 用 1,023 軸）。讀 `s4/cook/bias.npy`、`docs.csv`、`labels.csv`、`axes.csv`；主題用 `s3/cap/labels_gptoss_cook.jsonl`、`labels_gemma_cook.jsonl`，依 `frames.topic_weights` 的規則（D-025）。
- news：`python -m steps.s7_eval.e5_io --pack output --dataset news --boot 200`（`--n` 抽樣篇數，0 為全部；`--split`）。讀 `s5/s5_bias_v1.npy`（memmap）、`s5_score_rows_v1.csv`、`s5_axes_v1.csv`、`s4/s4_frames_llm_v2.jsonl`、`s3/s3_topics_v1.jsonl`。
- Plan D 結構（`output/<資料集>/`）時可用 `--dataset news|cook`，走 S6 的 `load_set`，尚未在真實資料上試過。
- 軸檔：設計 A `axes_zh_frame_provisional.csv`（資料包的 1,023 軸中對到 113 條），設計 B `axes_zh_top1000.csv`（1,000 條）。axes_version `axes_zh_v2-eaddb39a`。
- 隨機 seed 42；對半重複 20 次取中位數；top_k 10。news 本機執行約 1 分鐘。

## 踩過的坑

- 資料包是扁平結構，不是 Plan D 的 `output/news/`、`output/cook/`，`load_set` 讀不到，所以加了 `--pack` 模式直接讀檔。
- `Projection._topic_essence` 會讀 `self.ok`，單獨呼叫時要先設好。
- `s5_bias_v1.npy` 758MB，超過 claude.ai 單檔 400MB 的傳輸上限，news 改在本機執行。

## 交接

- 下一步：用 Plan D 的正式資料重跑（Cook 274 篇、news 為 S6 用的那批），結果才能當正式 E5。資料包的 Cook 是 337 篇，news 標籤涵蓋全部 18.5 萬篇，抽到的 10,916 篇跟 S6 news 不是同一批。
- 交給誰：@建幃 這次在 `steps/s7_eval/` 新增了 E5 的檔案並在 README 加一節（使用者要求放在 s7），請確認可以接受，決定門檻後接進 `NODES["E5"]` 與 `run.py`（目前是 `NotImplementedError`）；@棨翔 S6 若改 essence 算法請同步 `e5_checks.py`（`tests/test_e5_matches_s6.py` 會提醒），或把 essence 開成 S6 公開函式；另請考慮補公平與資源相關的軸（見 `docs/evaluation/e5_profiles.md` 第 7 節）。
- 需要誰先交什麼：棨翔的 Plan D `output/news/`、`output/cook/`。
- `STATUS.md` 沒有改：E5 屬於 s6（棨翔）與 s7（建幃）那兩列，照規則只能改自己的列。

## 對規範文件的影響

- 《研究方法定稿》第 7 節 E5：建議把衡量方式寫成「信度：對半信度（Spearman-Brown 校正）為主、bootstrap 穩定度為輔；區辨效度：essence cosine 與 gap，附標籤共現與控制後相似度」，並說明表面效度另由 `profile_check.csv` 判讀。由使用者決定是否改。

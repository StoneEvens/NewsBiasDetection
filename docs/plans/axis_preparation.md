# Tool: Axis preparation (formerly Plan 4b)

Selecting an axis set from a large antonym list. A tool outside the pipeline (`tools/prepare_axes.py`,
`newsbias/axis_preparation.py`); it runs after step 4 and writes the axis files that step 5 onward read.

## Outcome (22 Nov)

Built and closed; committed as 971fc78 on `framing-analysis`. Stages 1-5 run on the full corpus
(12,424 articles): 7,556 axes in the pool, 8 dropped for too-alike poles, 1 repeat, about 3,860 kept
after merging at |r| > 0.8. Thresholds decided 22 Nov (pole similarity 0.95, merge |r| > 0.8, no
spread cut-off; review depth = top 300 by spread plus the must-have list). Hand decisions
(frame | description | drop) are kept in `resources/axes/axis_decisions.csv` and survive every
rerun (confirm-first). The provisional review gives a frame set of 113 axes and a description set
of 258; nothing is confirmed yet. Still open, outside this tool: hand-picking the sets with
co-workers (tracked in the roadmap's Tools section), then a separate plan to switch steps 5, 8-9
and 10 to the confirmed sets. The sections below are the plan as it was worked on, kept as the
record; names before 22 Nov are the old ones (Plan 4b, `select_axes.py`, `output/04b_axes/`).

**Status: closed (22 Nov), committed as 971fc78 on framing-analysis.** The tool is complete: selection, thresholds decided, confirm-first hand decisions and writing the two axis sets. What remains is not tool work: hand-picking the axes with co-workers (open item below), then a separate plan to switch steps 5, 8–9 and 10 to the confirmed sets.

**Renaming to "Axis preparation" (decided and done 22 Nov; the rest of this section keeps the old names where it records what was run before).** Plan 4b stays a tool outside the pipeline, and drops its step number so the steps (`run.py`, 1–10) and the tools are clearly apart. It runs after step 4 (it needs step 4's word vectors, vocabulary and word counts) and writes the axis files that step 5 onward read; the pipeline itself always reads fixed axis files, so scores stay comparable across runs until the axes are deliberately refreshed.

- **Names:** `newsbias/axis_selection.py` → `newsbias/axis_preparation.py`; `tools/select_axes.py` → `tools/prepare_axes.py` (same commands: `embed`, `select`, `write`); config section `axis_selection:` → `axis_preparation:`; output folder `output/04b_axes/` → `output/axis_preparation/` (moved, not recomputed); tests renamed to match. `output_2026-01/04b_axes/` stays as it is (an archive).
- **Output folders:** tools get their own folder map next to `STEP_DIRS` in `newsbias/common.py`, so numbered folders belong to pipeline steps only.
- **Docs:** this section becomes "Tool: Axis preparation" under a Tools heading; the axis report and the progress report say "axis preparation" instead of 4b.
- **Not changed:** what the tool computes, its thresholds, and its results. The remaining work stays as listed: refresh the review on the full corpus, confirm `review_sets.csv`, write the frame and description axis files, then point steps 5, 8–9 and 10 at them (a separate plan).

**How to use the tool (for the README).** Run after steps 1–4; settings in the `axis_preparation` section of `config.yaml`; results in `output/axis_preparation/`.

```
python tools/prepare_axes.py embed            # embed new pole words (needs the GPU; once per new list or hand-added pair)
python tools/prepare_axes.py select           # stages 1-5 (CPU); writes candidates.csv, groups.csv, sizes.csv,
                                              # to_review.csv and confirmed_conflicts.csv
python tools/prepare_axes.py confirm --from output/axis_preparation/review_sets.csv
                                              # merge a reviewed file's decision column into
                                              # resources/axes/axis_decisions.csv
python tools/prepare_axes.py write --sets     # write axes_zh_frame.csv and axes_zh_description.csv from the decisions
python tools/prepare_axes.py write --size N   # (trials) write the top-N kept axes by spread as an axis file
```

1. **Review:** fill the `decision` column of `review_sets.csv` (first time) or `to_review.csv` (after a refresh) with `frame` (both sets), `description` (description set only) or `drop`; leave rows blank to decide later. In Excel, save as "CSV UTF-8".
2. **Confirm:** `confirm --from <that file>`. A later decision on the same axis replaces the earlier one. A pair not in the antonym list can be added by giving it a decision (run `embed` once for its words).
3. **Refresh** (more articles, another antonym list): `select`. Confirmed axes are always kept and never merged; dropped axes leave the pool; `to_review.csv` lists only undecided axes in the top 300 by spread; `confirmed_conflicts.csv` lists confirmed pairs that now correlate above 0.8, for a decision.
4. **Write:** `write --sets` once the sets are final; switching the pipeline to them is a separate plan (`axes.file` in `config.yaml`).

**Status: proposed (20 Nov).** Replace today's 168 axes with a set selected from a large antonym list (7,430 Traditional Chinese pairs from the Ministry of Education dictionaries, found by a co-worker: `resources/axes/candidates/candidates_zh_tw.xlsx`), shrinking it step by step to a clear, non-redundant set. The pipeline does not change: the new set is a normal axis file in `resources/axes/`, `axes.file` in the config points to it, and steps 4–8 are rerun.

## Why

- **Today's 168 axes were never selected or tested.** They come from the old program's draft (`axes_zh_sample.tsv`, 17 Oct): 124 of FrameAxis's 1,828 WordNet pairs and 44 nouns and verbs added by hand, described only as "news-relevant". The translations were flagged as drafts and never reviewed.
- **Known faults:** 45 axes pair a word with its negation, and in 34 the negated pole picks up any 不/非/無 word (follow-up from Plan 4); several near-duplicates (民主/不民主 and 民主/威權, 建設/摧毀 and 建設性/破壞性); 800 axis pairs correlate at |r| > 0.7.
- **More axes will not raise accuracy.** Every axis score is a projection of the same article vector m (the frequency-weighted average of its unit word vectors, 2,560 dimensions): bias = m · a. All of m (the mean-vector baseline) scores A 0.869 / 0.647, B 0.880 / 0.645, C 0.770 / 0.500 (AUC / F1), against 0.859 / 0.653, 0.900 / 0.670, 0.804 / 0.531 for today's 168 axes. So the aim is a clearer set at the same accuracy, which makes the frame essences easier to explain.

## Input

The list goes in `resources/axes/candidates/` (created 20 Nov, with a README recording each file's source, language and licence). Files there are inputs only; the pipeline never reads that folder, and the axis-file tests only check files directly in `resources/axes/`.

**First look at the list (20 Nov):** 7,430 pairs, Traditional Chinese, no empty, self or repeated pairs. 1,969 pairs are idioms on both sides (一丘之貉 ↔ 與眾不同); 1,478 pairs have both poles in our 21,112-word vocabulary, 3,752 have neither. Only 4 are X / 不X negation pairs. 42 of today's 168 axes are in the list as exact pairs, and most other concepts appear with another partner (正確/謬誤, 合法/違法, 民主/獨裁); missing are mainly formal pairs (合憲/違憲, 授權/未經授權, 黨派/超黨派). **Pool** = the 7,430 pairs plus the 126 of today's axes not in the list (about 7,556 axes).

## Stages

1. **Prepare:** both poles in Traditional Chinese (if the list is English: draft translations with the local language model, keep the English as labels); embed the pole words (only new words are embedded); drop pairs whose poles are too alike to give a direction (pole similarity above a cut-off, set after looking at the distribution).
2. **Clean:** flag negation pairs (one pole = 不/非/無/未 + the other), without dropping them here; drop exact and near-exact repeats.
3. **Merge near-duplicates:** correlate every two axes' bias scores across our 3,514 articles; group axes above a threshold (proposed |r| > 0.8); keep one per group: a non-negated pair over a negated one, then the pair whose poles are furthest apart in the embedding, or the clearer one when that is close. So a negation pair is dropped only when its group has a non-negated pair carrying the same meaning (agreed 20 Nov), and no concept is lost. Negation pairs that remain are checked for picking up unrelated 不/非/無 words (the words furthest towards the negated pole, as in `axis_words.csv`) and sent to the hand review (stage 6) if they do.
4. **Keep what varies in news:** drop axes on which our articles barely vary (lowest spread of bias across the 3,514 articles).
5. **Pick the size:** run step 8-2's evaluation (designs A–C, with the topic-only, mean-vector and random-axes baselines) on sets of about 100, 168, 300 and 500 axes; choose the smallest that keeps accuracy within noise of today's and gives each frame clear, distinct top axes.
6. **Review by hand:** translations and word senses of the final set.

**No frame labels in stages 1–4.** Choosing axes because they separate the frames on our labelled articles would make step 8-2's evaluation on the same articles look better than it is. Stage 5 compares sizes only; if a stage ever needs labels, it uses Cook's train + dev articles only.

## Code and outputs

- A tool, `tools/prepare_axes.py` (not a pipeline step), in two parts: `embed` embeds the pole words not yet in step 4's vector cache (needs the GPU: run by Steven; about 9,800 words, a few minutes); `select` runs stages 1–5 from the cache and step 4's word counts (CPU only, so it can be rerun with other thresholds). It writes `output/axis_preparation/`: `candidates.csv` (every pair, with its stage and the reason it was dropped), `groups.csv` (near-duplicate groups and the pair kept), `spread.csv`, `sizes.csv` (step 8-2 results per size); and the chosen set as `resources/axes/axes_zh_v2.csv`. Near-duplicates are grouped greedily: axes are taken in the keeping order (decision below), and each joins the first kept axis it correlates with above the threshold, or is kept itself, so no two kept axes exceed the threshold.
- The size runs reuse step 8-2's functions on a temporary axis set, without touching `output/08_frames/`.
- Tests: the new axis file passes the existing axis-file checks; the tool's grouping and negation rules get unit tests.
- Old outputs are kept: `axes_zh.csv` stays, so the current results can be reproduced by switching `axes.file` back.

## Decisions for 4b

**First run (21 Nov):** 7,556 axes in the pool; 8 dropped for too-alike poles, 1 repeat, 3,654 merged at |r| > 0.8, 3,893 kept (61 of today's axes). Mean AUC / micro-F1 by number of axes (top by spread): today's 168: A 0.859 / 0.653, B 0.900 / 0.670, C 0.804 / 0.531; top 100: 0.879 / 0.654, 0.896 / 0.669, 0.812 / 0.540; top 168: 0.876 / 0.652, 0.899 / 0.668, 0.813 / 0.535; top 300: 0.868 / 0.626, 0.902 / 0.675, 0.803 / 0.526; top 1,000: 0.858 / 0.601, 0.898 / 0.667, 0.782 / 0.503. So about 100–168 axes match today's set. Findings: our articles' axis scores are highly redundant (10 principal components carry 79% of the variation over all axes), so correlation also groups axes of different meaning (illegal/legal with 平和/險惡, r = −0.87, axis cosine −0.37), and the keeping order picked some obscure pairs; ranking by spread favours axes that differ between topics (topic explains 34% of the top 100's variation, 22% of today's). 13 negation pairs remain, most dominated by unrelated negated words (民主/不民主 100%).

**Changes after the first run (agreed 21 Nov):** keep grouping by correlation (the gain is real: more detail with fewer axes); keep ranking by spread across all articles, not within topic, since later steps compare across topics; choose each group's kept axis for meaning: a non-negated axis, then one of today's axes, then a pair whose poles both occur in our articles, then the more common pair (pole words' article counts), replacing "poles furthest apart"; Claude goes over the top 300 and suggests which hard-to-interpret pairs to drop, and Steven decides.

**Second run and review (21 Nov):** with the new keeping order, 3,875 axes kept, 106 of them today's; accuracy unchanged. Claude reviewed the top 300 by spread (`output/04b_axes/review_top300.csv`): A obscure, archaic or idiomatic (77), B everyday or physical (47), C ambiguous or not a real opposite (44), D same idea as a kept axis (17); the 115 left score A 0.872 / 0.674, B 0.901 / 0.657, C 0.804 / 0.539, and the 185 dropped ones about the same (0.860 / 0.607, 0.902 / 0.666, 0.803 / 0.522). 115 axes reproduce 97% of all candidate axes' scores (today's 168: 98%), so fewer axes lose almost no information about the articles; what dropping costs is a named axis for each concept. Accuracy falls with many axes because Σ is estimated from few labelled articles (A holds to about 168 axes with 217 articles, B to about 500 with 800).

**Two axis sets (agreed 21 Nov):** a **description set** for step 10 (outlet comparison: no labels, so it can be larger) and a smaller **frame set** for steps 8–9. Description set = the top 300 without archaic or idiomatic pairs (part of A) and without duplicates (D); obscure but modern pairs (rest of A), everyday ones (B) and ambiguous ones (C) stay. Frame set = the description set filtered by a meaning-based threshold, never by frame labels: no B or C pairs, both poles in at least about 5 of our articles, at most about 170 axes (top by spread), plus a short hand list of must-have concepts the merging removed (合法/違法, 合憲/違憲 …). To be tried and judged on its results.

**By number of labelled articles (21 Nov, ten-month corpus):** nested samples equal per month, 1,000 / 3,000 / 9,850 (`output/_tmp_compare/label_size.py`, `label_size.csv`). Design B micro-F1 (5-fold, model labels): frame set (113) 0.643 / 0.671 / 0.684; today's 168 0.643 / 0.675 / 0.689; description set (258) 0.646 / 0.682 / 0.699; top 1,000 0.649 / 0.692 / 0.715. So with about 10,000 labels, more axes pay off (1,000 axes +0.031 over 113), as the labelled-article limit predicted. Pooled model (Cook train + dev + the sample) tested on Cook's 57 test articles against the coders, AUC / F1: today's 168 0.895 / 0.716 → 0.899 / 0.674 → 0.885 / 0.662; frame set 0.890 / 0.701 → 0.896 / 0.681 → 0.889 / 0.651; top 1,000 0.898 / 0.689 → 0.908 / 0.700 → 0.901 / 0.690: more model labels move the frames towards the models' definitions and do not improve agreement with the coders (within noise of ±0.07 F1). Topic option 2 on design B (frame set): −0.021 AUC / −0.024 F1 at 1,000 labels, −0.009 / +0.001 at 3,000, −0.008 / −0.002 at 9,850; the same for every axis set; topic share about 0.42 → 0.23 throughout. Open: the frame set's size depends on what the final model trains on (pooled with about 10,000 model labels: a few hundred axes help a little; mainly Cook's human labels: about 100–170).

- [x] The list: Traditional Chinese, so no translation is needed. Work from this deduplicated version first; ask for the fuller version with its groups (`group_id`, `member_pairs` …) only if the new set beats today's 168 (agreed 20 Nov). Licence allows derivative works (confirmed 20 Nov).
- [x] Thresholds (decided 22 Nov, from a rerun on the full corpus, output/_tmp_compare/thresholds_axes.csv): pole similarity stays at 0.95 (drops only 8 clearly broken pairs; 0.9 would also drop meaningful ones such as 故殺/誤殺, and no frame-set axis is above 0.84); the merge cut-off stays at |r| > 0.8 (above 0.9 only true duplicates merge, 0.8–0.85 mixes synonyms with unrelated pairs that move together in news, and 0.8 keeps the frame set decorrelated); no spread cut-off: spread only orders the review list (review depth: top 300 by spread plus the must-have list), since must-have concepts rank between about 350 and 3,861
- [x] Confirm-first refresh (approved 22 Nov; built now, so reviewed axes survive as soon as they are confirmed; the pipeline keeps today's axes until the sets are written and switched to). Design: hand decisions live in resources/axes/axis_decisions.csv (axis_id, left, right, decision = frame | description | drop, note; frame axes are in the description set too; blank = not decided). A reviewer fills the decision column of review_sets.csv or of a refresh's to_review.csv and runs prepare_axes.py confirm --from <file>, which checks the values and merges them into the decisions file (a later decision on the same axis replaces the earlier one). In select: confirmed axes (frame or description) join the pool even if not in the candidate list (hand-added pairs; embed covers their words), are never dropped by stages 1–2, and come first in the keeping order and are always kept, so a refresh cannot merge or swap them; two confirmed axes above the merge cut-off go to confirmed_conflicts.csv for a decision; dropped axes leave the pool at stage 2. to_review.csv lists undecided kept axes in the top 300 by spread (review_depth), with an empty decision column. write --sets writes the frame and description axis files from the decisions; write --size N stays. Tests for each rule
- [ ] Confirm the axis sets by hand, gradually (built 22 Nov: 10 tests pass; a trial on the full corpus with the provisional review as decisions kept all 258 confirmed axes, dropped the 67 rejected ones, listed 11 confirmed pairs above 0.8 and 88 undecided axes in the top 300). Fill the decision column of output/axis_preparation/review_sets.csv, then prepare_axes.py confirm --from that file; nothing is confirmed yet
- [x] How the kept pair of a group is chosen (agreed 20 Nov): a non-negated pair first (agreed 20 Nov), then a pair whose both poles occur in our articles (so a common pair beats a rare idiom carrying the same meaning), then the pair whose poles are furthest apart
- [ ] Final size, after stage 5
- [x] Taiwan-specific pairs: no hand additions (agreed 20 Nov). 本土/外來 is one of today's 168 axes, so it is in the pool already; 統一/獨立 is in neither list (today's only 獨立 axis is 依賴/依附 vs 獨立) and can be added later as one row if wanted.
- [x] Today's 168 axes join the pool and go through the same stages on equal terms, so the formal and legal concepts the dictionary lacks (合憲/違憲, 授權/未經授權, 官方/非官方 …) can be kept (agreed 20 Nov)

## Order of work

1. The list goes into `resources/axes/candidates/`; record its source and licence in the README there.
2. Look at the list (size, language, overlap with today's 168 and with FrameAxis's 1,828) and settle the open decisions above.
3. Build the tool, run stages 1–5, review the final set (stage 6).
4. Switch `axes.file`, rerun steps 4–8, and compare with today's results before adopting it.

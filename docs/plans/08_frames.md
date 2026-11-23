# Plan 8: frames (step 8-1 labels, step 8-2 frames)

Research question: can we tell, in a mathematical and explainable way, which frames an article
uses from its microframes (its scores on the 168 antonym axes)?

This plan replaces the earlier Plan 8 (logistic regression per frame) and Plan 8b (language-model
labels and joint essences). Their code is kept in `output/_tmp_compare/old_code/` (never
committed); their results are summarised under "History" below. The living version of this plan
is the project roadmap (Claude Doc, Plan 8).

## Step 8-1: labels (`python run.py llm_labels`, `newsbias/llm_labels.py`)

Language models label frames on Cook et al.'s 274 scored articles (to check them against the human
coders) and on a sample of our articles (274, equal per outlet), so step 8-2 can train and test on
our own corpus. Output: `output/08-1_llm_labels/`.

- **Codebook:** Cook et al.'s Table 1 definitions word for word, with a Chinese translation
  (`resources/frames/frame_definitions.tsv`), and no extra instructions, as the coders saw it.
  Then the title and the first 1,500 characters of the cleaned text.
- **Answer:** a strength 0-3 per frame (0 absent, 1 mentioned, 2 clearly used, 3 central).
- **Models:** Qwen 3.5 9B with thinking and Gemma 4 E4B without thinking. Ministral 3 8B,
  InternLM3 8B, GLM-Z1 9B and Granite 4.2 8B were tried; none improved on the two (their answers
  stay in the cache, their config lines commented out).
- **Combining:** the two strengths are added (0-6). A frame is present when the total reaches
  that frame's cut-off, set by matching frame share (PCut, Yang 2001): on Cook's train + dev
  articles, the total at which the share of articles marked is closest to the coders' share (ties
  to the lower total). Saved in `cutoffs.csv`; carried to our articles as totals, not shares.
  Majority voting and one fixed cut-off stay available as settings.
- **Benchmark:** per split (all, train + dev, test), source and frame: AUC, precision, recall,
  F1, F1 against each coder, F1 at strength 3; the human bar (coder 1 vs coder 2); how often two
  models make the same mistake.
- **Caching:** answers are kept per model, thinking setting, note and prompt; a new model only
  asks for itself. A model entry may carry a `note` before the codebook (trial only), `vote:
  false`, and `send_reasoning: false` (models without a thinking switch).

### Results (14 Nov)

| Labels on Cook's articles | train + dev F1 | test F1 |
|---|---|---|
| Qwen alone (strength >= 2) | 0.644 | 0.663 |
| Gemma alone | 0.630 | 0.670 |
| Qwen + Gemma, one cut-off (average >= 1.5) | 0.651 | 0.685 |
| **Qwen + Gemma, share-matched cut-offs** | **0.692** (5-fold CV 0.692) | **0.721** |
| Coder 1 vs coder 2 (human bar) | 0.650 | 0.659 |

- A note telling the models that a frame is not the topic did not help (F1 0.630 -> 0.628).
- Weighting the models by their precision per frame did not help; the per-frame cut-off does.
- Political is over-marked by every model family (34% of articles at the strictest cut-off,
  coders 11%; precision about 0.29, recall about 0.91).

### Open

- Hand check of our labels: `check_sample.csv` (137 rows). Until done, results on our articles
  rest on unchecked model labels.
- Follow-up: a per-article review of all 274 of our articles (add and remove frames), so missed
  frames are caught too.
- Label more of our articles later (rare frames: Cultural identity 3%, Morality 7%).

- **Per-month sample (21 Nov):** `llm_labels.per_month` labels a fixed number of our articles per
  month, already-labelled ones first; see Plan 1b in `docs/plans/01_skeleton_and_load.md`.

## Step 8-2: frames (`python run.py frames`, `newsbias/frames.py`)

1. **Labels:** Cook with the coders' labels; ours with the Qwen + Gemma labels.
2. **Essence:** for each frame, the mean difference of the standardized axis scores between
   articles with and without the frame (reported as Cohen's d).
3. **Score:** weighted projection, frame score = essence . inverse(Sigma) . standardized scores,
   Sigma the Ledoit-Wolf covariance of the axis scores after regressing out the frame labels.
4. **Yes/no:** cut-offs matching frame share, fitted on out-of-fold training scores.
5. **Evaluate** in three designs, each against topic only, the average word vector and 100 sets of
   random word-pair axes, with bootstrap intervals: A Cook train + dev -> Cook test (coders);
   B ours, 5-fold (models); C Cook -> ours. Learning curve on design A.
6. **Compare the halves:** each frame's d across the axes from Cook alone and from ours alone,
   correlated, with a bootstrap interval; thin when a half has fewer than 15 articles with the frame.
7. **Describe** on Cook with the coders' labels as before (d, intervals, within-topic d, q values,
   word drivers, the 196-row hand check `profile_check.csv`, kept once marked), plus d on ours,
   d pooled and the final model's detection weights.
8. **Save** the pooled model (Cook coders + ours models) for step 9 and a Cook-coders-only model
   for the robustness check in step 10.

Decisions (14 Nov): mean difference and weighted projection only (logistic regression, joint
essences and inversion removed); share-matched cut-offs; all three designs reported; Political
labels on ours used for now with a caveat (they lean towards "politics in the news"); the halves
compared on all 14 frames.

### First results (14 Nov, `output/08_frames/`)

| Design | our axes AUC | F1 | topic only AUC | average word vector AUC | random axes AUC (ours above) |
|---|---|---|---|---|---|
| A Cook -> Cook test | 0.859 | 0.653 | 0.765 | 0.869 | 0.866 (10%) |
| B ours, 5-fold | 0.859 | 0.615 | 0.714 | 0.856 | 0.854 (89%) |
| C Cook -> ours | 0.810 | 0.536 | 0.702 | 0.764 | 0.803 (85%) |

Learning curve (design A): mean AUC 0.787 / 0.829 / 0.851 / 0.859 and micro-F1 0.471 / 0.586 /
0.621 / 0.653 with 25 / 50 / 75 / 100% of the training articles: still rising.

## History

- Step 8 (logistic regression per frame, Cook only): mean AUC 0.876, micro-F1 0.636 on Cook's test.
- Step 8b (Qwen labels, joint essences with topics, inversion): joint 0.757 / 0.524; dropped.
- Sandbox comparisons (`output/_tmp_compare/`) chose mean difference + weighted projection and the
  share-matched cut-offs.

## Update (23 Nov): the refined design for step 8-2

Decided 23 Nov (roadmap, Step 8-2, "Plan 8-2 update: the refined design"); built and committed the
same day, before the final runs.

- **Labels:** the language models' labels on our articles are accepted as training data and as the
  answer key of design B; the hand check is no longer needed before 8-2.
- **Essence (`frames.essence: blend`, `frames.blend_k: estimate`):** the within-topic essence (mean
  difference inside each step-7 topic group with at least 3 articles on each side, weighted
  n1*n0/(n1+n0)) blended with today's essence: lambda = W / (W + k). k is estimated in every fit
  from that model's own training articles, one k for all frames (empirical Bayes): k = sigma2 / tau2.
  Sandbox: k about 13 on Cook and 14 on ours; on our articles lambda is 0.93-0.99 (effectively the
  within-topic essence, topic share 42% -> 23% at no cost), on Cook it falls back towards today's
  essence where topics hold few comparisons (Health).
- **Political:** like every other frame (reliability weights made no difference without pooling).
- **No pooling:** designs A (Cook train + dev -> Cook test, coders' labels) and B (ours, 5-fold, model
  labels). Final models `ours` (for step 9) and `cook_coders` (the check against human labels).
- **Axes:** `axes.file` = `resources/axes/axes_zh_v2.csv` (1,023 axes: the top 1,000 by spread minus
  the 67 the review dropped, plus the provisional frame set). Design B reads
  `axes_zh_top1000.csv`; design A the provisional frame set (113), since Cook's 217 training
  articles carry about 145 axes at most (frame set 0.653 vs top 100 of the 1,000: 0.612).
- **Reporting:** final labels as the main metric; design A is also scored against each coder beside
  their agreement with each other (`coders.csv`). `frame_essence_top20.csv` lists each frame's 20
  axes with the largest contribution (essence x detection weight) in the `ours` model.
- **Next:** rerun steps 4-6 (new axis file) and 8-2; then compare 8-1's `cutoff: share` with the
  co-worker's `cutoff: f1` on this design.

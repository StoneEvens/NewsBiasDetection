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

## Outcome (24 Nov): step 8 closed

Final settings (`config.yaml`): 8-1 `cutoff: share`; 8-2 `essence: blend`, `blend_k: estimate`,
`designs: [A, B]`, `axis_sets` A = `resources/axes/axes_zh_frame_provisional.csv` (113 axes),
B = `resources/axes/axes_zh_top1000.csv` (1,000 axes), `final_models: [ours, cook_coders]`;
`axes.file` = `resources/axes/axes_zh_v2.csv` (1,023 axes). Code: 3f123c9 and 291e54e.

**8-1 (labels).** Qwen 3.5 9B and Gemma 4 E4B, both without thinking; strengths added, share-matched
cut-offs fitted on Cook train + dev. On Cook's test articles the vote reaches micro-F1 0.714 against
the final labels and 0.652 / 0.682 against coder 1 / 2 (the coders reach 0.660 with each other);
on all 274 articles 0.677. The models' labels are accepted as training data (23 Nov). Our labelled
sample: 9,850 articles (Plan 1b). A co-worker's alternative, per-frame cut-offs maximising F1
(`cutoff: f1`), was tried and not adopted: it marks 3.2 frames per article on ours instead of 2.4
(Quality of life 53% against 19% for the coders on Cook), does not bring the labels closer to the
coders on Cook's test set (0.701 vs 0.714), and its higher ours -> ours F1 (0.758) is scored against
that easier answer key (`output/_tmp_compare/cutoff_compare.csv`).

**8-2 (frames), output/08_frames/ (24 Nov run):**

| Design | Axes | Mean AUC [95%] | Micro-F1 [95%] | Estimated k |
|---|---|---|---|---|
| A: Cook train + dev -> Cook test (coders' labels) | frame set, 113 | 0.864 [0.821, 0.898] | 0.653 [0.589, 0.711] | 16.2 |
| B: ours, 5-fold (models' labels) | 1,000 | 0.924 [0.922, 0.926] | 0.717 [0.712, 0.722] | 15.6 |

- Against each coder, design A reaches 0.600 / 0.598 (coders with each other 0.659): about 0.06 below
  human agreement overall, at or above it on about half the frames (`coders.csv`). Against the final
  labels it lies between GPT-4o (0.560) and fine-tuned XLM-R (0.719) as reported by Cook et al.
- Baselines: topic only A 0.765 / 0.544, B 0.774 / 0.493; average word vector A 0.866 / 0.648, B 0.918 /
  0.710. Random word-pair axes: ours beat 85% of random sets in A (113 axes) but only 45% in B: with
  1,000 axes accuracy comes from the article vector itself, and the axes' role is explanation.
- Weakest frames in B: Morality 0.472, Fairness 0.514; in A: Public opinion 0.375, Legality and
  Quality of life 0.444.
- Explanation: `frame_essence_top20.csv` ranks each frame's axes by the essence alone; clear for Crime,
  Security, Economic, Legality, External regulation; noisy for Morality, Fairness, Public opinion and
  partly Political, where many top axes are unreviewed.
- Why Cook's test set stops at about 0.65 for models trained on our labels: they learn the language
  models' definitions (about 0.71 against the models' labels on Cook), and those labels agree with the
  coders at 0.714; the two gaps add up. Cook's own 217 training articles limit design A (learning curve
  still rising, about 145 axes at most). Details in the axis progress report (21 Nov report, 23 Nov
  sections).

Carried over to the roadmap's "Open items": hand-picking the axis sets (and then explaining by reviewed
axes), tightening the topic descriptions, labelling more articles, the sandbox scripts in
`output/_tmp_compare/`, and steps 9-10.

## Roadmap record of Plan 8 (as of 24 Nov)

The plan as it stood in the roadmap when step 8 was closed, kept here when it left the roadmap.

### Plan 8: frames (step 8-1 labels, step 8-2 frames)

**Status: in progress (consolidated 14 Nov; 8-1 and 8-2 built and run).** Step 8 answers the research question: can we tell, in a mathematical and explainable way, which frames an article uses from its microframes (axis scores)? It has two parts. **8-1** gets frame labels from language models and checks them against human coders. **8-2** learns each frame's essence from labelled articles, scores articles by weighted projection, evaluates three ways and saves the model for step 9. This replaces the earlier Plan 8 (logistic regression) and Plan 8b (language-model labels and essences); their text is in this doc's history (revision 142) and becomes `docs/plans/08_frames.md` and `08b_llm_frames.md` when that code is committed.

#### Why this design (sandbox tests, 13–14 Nov)

Mean AUC. Cook = official test split (57 articles, coders' labels, trained on train + dev); ours = our 274 articles, 5-fold, model labels (thinking).

| Method | Cook | Ours | In the plan? |
|---|---|---|---|
| **Weighted projection: mean-difference essence · Σ⁻¹ · article** | **0.859** | **0.837** | **yes: the method** |
| Logistic regression per frame (old step 8) | 0.876 | 0.831 | no: the reference it was checked against |
| Weighted inversion: joint essence, all frames at once | 0.811 | 0.806 | no |
| Old step 8b: joint essence, unweighted inversion | 0.757 | 0.758 | no |
| Unweighted projection, contrast or joint essence | 0.73–0.77 | 0.74–0.76 | no |
| Baselines: topic only / random word-pair axes / mean word vector | 0.765 / 0.873 / 0.894 | 0.663 / 0.822 / 0.851 | yes, as baselines |

Also found: a model trained on Cook carries over to our articles almost unchanged when the label sources match (0.82 vs 0.83); accuracy still rises by about 0.02 per 55 extra labelled articles; dropping or compressing correlated axes changes nothing. Scripts and result tables: `output/_tmp_compare/`.

### Step 8-1: labels (`python run.py llm_labels`)

Language models label frames on Cook's articles (to check them against human coders) and on a sample of our articles (to train and test 8-2 on our own corpus). Slow, so it is its own step. Writes `output/08-1_llm_labels/`.

#### What it does

- **Codebook:** the 14 definitions of Cook et al.'s Table 1 word for word, with a Chinese translation (`resources/frames/frame_definitions.tsv`), and no extra instructions, as the human coders saw it (agreed 14 Nov). Then the article's title and the first 1,500 characters of the cleaned text.
- **Answer:** a strength 0–3 per frame (0 absent, 1 mentioned, 2 clearly used, 3 central); strength 2 or more counts as present.
- **Articles:** the 274 scored Cook articles, and a sample of ours, equal per outlet (`sample_size`, now 1,000, nested so it always holds the first 274; more labels help 8-2).
- **Models:** Qwen 3.5 9B without thinking (from 16 Nov; with thinking until then) and Gemma 4 E4B without thinking (settled 14 Nov after five other models were tried; see the pilot below). Other models' answers stay in the cache.
- **Combining (agreed 14 Nov):** the two models' strengths are added (0–6 per article and frame; the average is kept too). A frame is present when the total reaches that frame's cut-off. The cut-off is set by **matching frame share** ("PCut", Yang 2001): on Cook's train + dev articles, the total at which the share of articles marked comes closest to the share the coders marked (ties go to the lower total). The cut-offs are saved (`cutoffs.csv`) and carried to our articles as totals, not as shares, so our articles keep whatever frame shares the models find. Cook's test articles are the honest check. Sandbox: micro-F1 0.692 on train + dev, 0.692 in 5-fold cross-validation, 0.721 on the test articles (one cut-off of 3 for all frames: 0.651 / 0.685). The rule was picked after seeing three rules' test scores, all within noise; the paper says so. Majority voting stays available as a setting.
- **Benchmark against Cook's coders:** per frame and model: AUC, precision, recall, F1; and the human bar, coder 1 vs coder 2, with each model and the vote against each coder.
- **Hand check:** `check_sample.csv`, 10 of our articles per frame, marked right or wrong.

**Where it stands:** Qwen with thinking reaches mean AUC 0.860 and micro-F1 0.648 against Cook's labels (GPT-4o in the paper: 0.560; fine-tuned XLM-R: 0.719). Against a single coder it reaches 0.59–0.61, where the two coders reach 0.652 with each other: about as good as a human on 10 of 14 frames, clearly below on Political (0.39 vs 0.71), Morality (0.41 vs 0.80) and Public opinion (0.45 vs 0.56).

#### Code and outputs

- `newsbias/llm_frames.py` becomes `newsbias/llm_labels.py`: labelling and the benchmark only (its essence and scoring code moves to 8-2).
- Labels are kept per model and run (a `model` column in `labels_cook.csv` / `labels_ours.csv`), so a new model adds rows instead of replacing Qwen's; models that reject the "thinking off" setting are sent without it, and logged.
- Config section `llm_labels:` (was `llm_frames:`), with `models` (list) and `vote`.
- Output `output/08-1_llm_labels/`: labels, cache, benchmark, check sample. Moved from `output/08b_llm_frames/`; nothing is relabelled.

#### Decisions for 8-1

- [x] Its own step, named 8-1 so it reads as a new step, not a patch of plan 8 (agreed 14 Nov)
- [x] Codebook unchanged, no extra instructions (agreed 14 Nov)
- [x] Pilot with Gemma and Mistral; majority vote, average strength stored (agreed 14 Nov)
- [x] Trial a general "a frame is not the topic" note before the unchanged codebook, with Gemma E4B, as a separate source outside the vote (agreed 14 Nov)
- [x] Models: Qwen (thinking) + Gemma E4B (no thinking); Ministral, InternLM3, GLM-Z1 and Granite tried and left out (agreed 14 Nov)
- [x] Qwen with thinking **off** + Gemma from now on (agreed 16 Nov; replaces Qwen with thinking). Share-matched micro-F1 0.678 in 5-fold cross-validation and 0.714 on Cook's test articles, against 0.692 / 0.721 with thinking (coders 0.659); slightly lower on 11 of 14 frames, at most −0.06. Labelling takes minutes instead of about 13 hours per 1,000 articles, and more labelled articles should gain more than the 0.014 lost (the learning curve still rises). Political is not helped by thinking either (0.44 with, 0.38 without). Step 8-1 was rerun from the cache (all answers from step 8b): new cut-offs and `vote_ours.csv`; step 8-2 needs a rerun on them.
- [x] How many more of our articles to label with Qwen (no thinking) + Gemma: up to all 3,514 is now feasible (roughly 1–2 hours for both models); at least enough for 30+ articles per rare frame (Cultural identity 3%, Morality 7%). Settled by Plan 1b: 9,850 labelled (21 Nov); the rest of the about 35,000 later, if the learning curves still rise
- [x] Trial: label 1,000 of our articles (125 per outlet) and rerun 8-2 to see whether the extra labels help (agreed 16 Nov). Sampling is now nested (`sample_base: 274`): a larger sample always contains the first 274 articles, so only the 726 new ones are labelled and results stay comparable.
- [x] **Trial result (16 Nov; committed b72f521):** with 1,000 of our articles, design B rises from AUC 0.859 / F1 0.587 to **0.900 / 0.670** (intervals no longer overlap); Morality B F1 0 → 0.29, Cultural identity 0.15 → 0.46. Designs A and C barely move (A uses Cook only; C trains on Cook only). No frame is thin any more; halves agreement rises for Morality (0.14 → 0.41), Legality (0.77 → 0.86) and Policy (0.75 → 0.84), and stays at about 0.5 for Political and Public opinion. Random word-pair axes still match ours (B: 0.899 vs 0.900). Open: the pooled model is now 274 Cook + 1,000 ours, so our model-labelled half dominates its essences.
- [x] Combine by added strength with share-matched cut-offs per frame, fitted on Cook's train + dev articles and carried to our articles as totals (agreed 14 Nov)
- [x] Our 274-article sample: Qwen's answers are cached from step 8b, so only Gemma is asked (agreed 14 Nov)
- [x] **Pending: hand check of our labels (next meeting, with co-workers).** `output/08-1_llm_labels/check_sample.csv`, 140 rows (10 per frame), rebuilt from the 1,000-article sample on 16 Nov; mark `correct` y/n. Until it is done, 8-2's results on our articles rest on unchecked model labels (trusted for now, 14 Nov). Political first: the models over-mark it on Cook (35% marked vs 11% by the coders, even at the strictest cut-off). Not needed before 8-2 goes ahead: model labels accepted (23 Nov); check_sample.csv stays available for a spot check.
- [ ] **Follow-up: per-article review of our labels** (agreed 14 Nov). `check_sample.csv` only checks a sample of frames the models marked present, so it estimates precision but cannot catch missed frames. A review file with all 274 of our articles, the models' frames prefilled and a column to correct them (add and remove), would make our half "model-suggested, human-corrected": about 1–2 minutes per article. 8-2 reruns on the corrected labels without code changes. For the paper: note anchoring on the models' suggestions, and that it is one reviewer (a second reviewer on a subset gives a human-agreement figure).
- [ ] The two models' exact names as LM Studio lists them
- [x] Label more of our articles later (agreed 14 Nov), so rare frames get enough examples. Partly done: 1,000 labelled on 16 Nov (Cultural identity 36 articles, Morality 45). With Qwen (no thinking) + Gemma, the rest of the 3,514 takes about 1–2 hours. Best done after the hand check. Done under Plan 1b: 9,850 labelled (21 Nov).

### Step 8-2: frames (`python run.py frames`)

Learns each frame's essence from labelled articles and scores articles by weighted projection; evaluates three ways; saves the model for step 9. Writes `output/08_frames/`.

**Built and first run (14 Nov; committed as 7569643 with `docs/plans/08_frames.md`).** Mean AUC / micro-F1 with our axes: A (Cook → Cook test) 0.859 / 0.653; B (ours, 5-fold) 0.859 / 0.615; C (Cook → ours) 0.810 / 0.536. Topic only: 0.765 / 0.714 / 0.702. Average word vector: 0.869 / 0.856 / 0.764. Random word-pair axes: 0.866 / 0.854 / 0.803 on average; ours beat 10% / 89% / 85% of them. Learning curve (A): AUC 0.787 → 0.859 and F1 0.471 → 0.653 from 25% to 100% of the training articles, still rising. Halves (d correlation across the axes): 0.85–0.92 for Crime, Health, External regulation, Cultural identity (thin); 0.74–0.80 for Economic, Legality, Policy, Quality of life; 0.55–0.65 for Political, Public opinion, Capacity, Security, Fairness; Morality 0.29 [−0.21, 0.71]. Rare frames in design B (Cultural identity 7 articles, Morality 20) are too thin for 5-fold: no AUC for Cultural identity, F1 0 for Morality.

**Rerun with 1,000 of our articles (16 Nov; committed b72f521).** Mean AUC / micro-F1 with our axes: A 0.859 / 0.653 (unchanged; A uses Cook only); B 0.900 / 0.670; C 0.804 / 0.531. Mean AUC of the baselines (A / B / C): topic only 0.765 / 0.746 / 0.694; mean word vector 0.869 / 0.880 / 0.770; random word-pair axes 0.865 / 0.899 / 0.802 on average. Halves: Political 0.49, Public opinion 0.51, Morality 0.41 [0.01, 0.68]; every frame now has 15+ articles in each half.

#### What it does

1. **Learn**, from the training articles: each frame's mean-difference essence (average standardized axis scores of articles with the frame minus those without; reported as Cohen's d), and the reliability table Σ (how the axes vary and co-vary apart from framing; Ledoit–Wolf).
2. **Labels** (planned 14 Nov): Cook's 274 articles with the coders' final labels; our labelled sample (274 at first, 1,000 from 16 Nov, 9,850 from 21 Nov) with the Qwen + Gemma vote under the share-matched cut-offs (`output/08-1_llm_labels/vote_ours.csv`). Our labels are unchecked until the hand check is done.
3. **Compare the halves** before pooling: each frame's essence learned from Cook alone and from ours alone, compared as the correlation of their Cohen's d across the 168 axes, with a bootstrap interval, and as the overlap of their 10 strongest axes. Only for frames with at least `compare_min` articles with the frame in each half (proposed 15; now 12 of 14 frames on ours, not Cultural identity (7) or Morality (about 19, borderline)). Agreement means pooling is safe; disagreement is a finding about Taiwanese news.
4. **Score**: frame score = essence · Σ⁻¹ · article's standardized axis scores. The baselines (topic only, random word-pair axes, mean word vector) are scored the same way.
5. **Yes/no** by matching frame share: each frame's cut-off is set so that, on the training articles, the share scored as using the frame equals the share that do (agreed 14 Nov; best or tied micro-F1 in the tests, about 3 frames per article as in the labels). Best-F1, precision-target and 5%-false-alarm cut-offs stay available as settings.
6. **Evaluate** in three designs, each with baselines and bootstrap intervals, and an optional learning curve:

| Design | Trained on | Tested on | Answer key | Tells us |
|---|---|---|---|---|
| A. Cook's official test split | Cook train + dev (217) | Cook test (57), once | Human coders | How well microframes recover frames as humans define them; comparable with Cook et al. |
| B. Within our articles | Our labelled sample, 5-fold | The held-out fold | Language models | How well it works on Taiwanese news |
| C. Cook → ours | All Cook articles | Our labelled sample | Language models | Whether a Cook-trained model can be applied to our articles, as step 9 does |

5. **Describe**: the essence as d with intervals, within-topic d, detection weights (Σ⁻¹ × essence), word drivers, and `profile_check.csv` for hand checking. The 196-row hand check is built from the same numbers as before, so its marks carry over row by row.
6. **Save** the final model for step 9: essences, Σ⁻¹, cut-offs, each frame's training share, and the training scores with and without the frame. Step 9 reports a score and a yes/no per frame, and adds probabilities: P = 1 / (1 + exp(−(score ÷ s + shiftₖ))), with one shared scale s fitted on held-out training articles (about 5.5 now; refit every run) and a per-frame shift that makes the average probability equal the frame's share (agreed 14 Nov; sandbox Brier 0.108 on Cook's test set and 0.113 on ours, predicted and actual close in every bin).

#### Code and outputs

- `newsbias/frames.py` is rewritten around weighted projection: essences, Σ, scoring, cut-offs, the three designs, description and the saved model. Logistic regression, the joint essences and the inversion scorings are removed; their results stay in the table above and in `docs/notes/`.
- The sandbox scripts in `output/_tmp_compare/` become tests and are then deleted.
- Config section `frames:` gains `label_sets`, `designs`, `threshold` (default `share`) and `learning_curve`.
- Output `output/08_frames/`: evaluation by design and frame, essences, detection weights, profile_check, model.

#### Decisions for 8-2

- [x] Essence: mean difference only; method: weighted projection only (agreed 14 Nov)
- [x] Yes/no by matching frame share (agreed 14 Nov)
- [x] Probabilities added in step 9 with one shared scale and per-frame shifts (agreed 14 Nov)
- [x] Raw frame scores are per frame only (agreed 16 Nov): each score is w · z, and |w| differs between frames, so a raw score of 3 on Political and 3 on Economic do not mean the same thing. Within a frame, raw scores rank articles and outlets; across frames, compare only through step 9's probabilities (one shared scale, per-frame shift). Step 8-2's output is not used for cross-frame comparisons.
- [x] Evaluation: all three designs reported in the paper (agreed 14 Nov)
- [ ] Which design leads: B for frames where the models label about as well as a human coder; for the others, A plus the hand check of our labels (design C depends on the model labels just as B does)
- [ ] Final model for step 9: Cook's articles with the **coders' labels** plus our labelled sample with the **models' labels**, pooled (agreed 14 Nov; changed from model labels on both halves, since the coders' labels are better where they exist). Before pooling, each frame's essence is learned from each half separately and compared: where they agree, pooling is safe; where they differ, that is a finding about Taiwanese news. Political's model labels stay unreliable (share-matched F1 0.44 vs the coders' 0.69), so in our half Political carries a caveat or comes from the Cook half only. A Cook-coders-only model is kept as a robustness check for step 10.
- [x] Political: our half's model labels are used like the other frames for now (agreed 14 Nov), with a caveat: on Cook the models mark Political on 34% of articles where the coders mark 11% (precision about 0.29, recall about 0.91), so roughly two in three of our "Political" articles likely mention government or politicians without the frame as the coders use it. Our Political essence, the pooled one and design B's Political scores therefore lean towards "politics in the news" rather than the Political frame. Checks: the halves comparison, the hand check, and the pooled essence set against the Cook-only one.
- [x] Compare the halves on all 14 frames for now (agreed 14 Nov); frames with fewer than 15 articles with the frame in a half are flagged as thin, not dropped

- [x] **Labels: the language models' frame labels are accepted (decided 23 Nov, with co-workers).** Reasons: the models label about as well as one of Cook's coders against the other (F1 0.59–0.61 vs the coders' 0.652 with each other; on 10 of 14 frames as good as a coder), and the project proposes a method for predicting frames: if it predicts the frames the models mark, it should carry over to frames humans mark. So our 9,850 model-labelled articles count as training data and as the answer key for design B, and the hand check is no longer needed before 8-2 goes ahead. Kept as checks: design A (Cook's test articles against the coders) is reported beside B, so the carry-over to human labels is measured, not assumed; Political, Morality and Public opinion, where the models fall clearly below the coders, carry a caveat.
- [x] **Topic: within-topic essence blended with today's essence, k estimated (decided 23 Nov).** Essence = λ·within-topic + (1 − λ)·today's, λ = W / (W + k), W = sum over topics (at least 3 articles each side) of n₁n₀/(n₁+n₀). k is not set by hand: one k for all frames, estimated in each fit from that model's own training articles (empirical Bayes, k = σ²/τ²: noise variance over the true gap between the two essences). Sandbox: k ≈ 13 on Cook, 14 on ours; results within 0.005 of a fixed k = 10 and insensitive between 5 and 20 (output/_tmp_compare/blend_eb.csv). On our articles it is effectively option 2 (λ 0.93–0.99); on Cook it falls back towards today's where option 2 rests on little data (Health).
- [x] **Political: handled like every other frame (decided 23 Nov).** Without pooling, reliability weights changed nothing against the coders (output/_tmp_compare/opt2_political.csv).
- [x] **Training data: no pooling (decided 23 Nov).** Main model: our model-labelled articles (design B, 5-fold). Check against human labels: Cook train + dev → Cook test with the coders' labels only (design A), same method. The Cook → Cook result is the support that the ours → ours result holds on human labels.
- [x] **Axes: 1,000 axes for the frame model; per frame, the top 20 axes for interpretation (decided 23 Nov).** With about 10,000 labels design B rises with more axes (frame set 0.684, top 1,000 0.715). Each frame's essence is explained by its 20 strongest axes.
- [x] **Reporting: Cook's final labels are the main metric (compared with Cook et al.'s models and our language models); scores against each coder are reported too (decided 23 Nov).** Against each coder the method is about 0.06 below the coders' agreement with each other; against the final labels it is between GPT-4o (0.560) and fine-tuned XLM-R (0.719).
- [ ] **Open (next meeting, with co-workers): training data for the final model.** Options: (a) Cook with the coders' labels + our 1,000 with the models' labels (9,850 since 21 Nov), pooled unweighted (current); (b) the same, with Political's essence from Cook only (a `cook_only_frames: [Political]` setting, not built yet; best in the pooling trial); (c) Cook only. To be decided together with the hand check, which tells how far our labels can be trusted. 8-2 is changed only after this is decided.
- [x] Halves weighted equally: tried and not adopted (16 Nov); no better on either check.
- [x] No other human-labelled Chinese corpus uses these frames (searched 16 Nov). Cook et al. (2025) is the only one with the 14 frames; nearby sets label other things (sentence-level media bias in 300 COVID articles from Hong Kong, Taiwan and Singapore; news-pair similarity in SemEval-2022 Task 8). Machine-translating the English, Portuguese or SemEval-2023 corpora is ruled out, since translation changes the wording our axes measure. Training data stays Cook + our own articles.
- [ ] **Open (next meeting, with co-workers): topic.** Should a frame score mean "uses this frame" or "uses this frame more than other articles on the same topic"? If the second: option 2 (within-topic essence) in 8-2, or 8-2 unchanged and topic controlled in step 10's outlet comparison. Option 1 is ruled out (it leans more on topic); option 3 costs too much accuracy. Update 21 Nov: with 9,850 labels option 2 costs almost nothing on design B (micro-F1 0.689 vs 0.689) and halves the topic share (0.42 → 0.23); see the axis selection report.
- [x] Features: bias only; intensity tested and not added (agreed 17 Nov). Bias + intensity vs bias only, micro-F1: A −0.012 [−0.051, +0.028], B −0.018 [−0.029, −0.008], C −0.020 [−0.033, −0.007]; intensity alone does almost as well as bias (A AUC 0.868 vs 0.859), so it carries largely the same information, and 336 features make Σ noisier. Sandbox `output/_tmp_compare/intensity_test.py`; results in `intensity_test.csv`, `intensity_test_boot.csv`, `intensity_test_frames.csv`.

#### Plan 8-2 update: the refined design (proposed 23 Nov)

Builds the decisions above into step 8-2; then step 8-1's F1 cut-off (a co-worker's design, `cutoff: f1`, built 22 Nov) is tested on top of it.

- **Essence:** `frames.essence: today | within_topic | blend` (default `blend`) and `frames.blend_k: estimate` (or a number). The estimate: σ² = pooled within-cell variance of the standardised axis scores (cells = topic × frame label), τ² = mean squared gap between the within-topic and today's essence minus its expected noise σ²(1/W − 1/Wₜ), both averaged over the frames that have enough articles; k = σ²/τ², written to the outputs per run.
- **Designs:** B (ours, 5-fold, model labels) and A (Cook train + dev → Cook test, coders' labels), scored against the final labels and, for A, against each coder beside the coders' own agreement. C and pooling stay available as settings but are not run by default.
- **Axes:** the frame model reads a 1,000-axis file written by the axis preparation tool (`write --size 1000`); `axes.file` points to it, so steps 5–6 are rerun.
- **Explanation:** per frame, the 20 axes with the largest essence, alone, without detection weights (decided 23 Nov: the essence describes the frame, the weights only separate articles), from the model trained on our articles, each marked reviewed or not (frame_essence_top20.csv; committed 291e54e). If too many are hard to interpret, rank among reviewed axes only.
- **Tests:** the blend equals the within-topic essence when W is large and today's when W is 0; the k estimate is positive and finite; per-coder scoring.
- **Then:** commit; rerun 8-2 with `cutoff: share` and with `cutoff: f1` in 8-1, and compare.
- Settled 23 Nov: design A uses the provisional frame set (113): on Cook it scores 0.653 against 0.612 for the top 100 of the 1,000 (output/_tmp_compare/cook_top100.csv); the 1,000 axes are the top 1,000 by spread minus the 67 the review dropped (recorded as drops in resources/axes/axis_decisions.csv). axes.file = resources/axes/axes_zh_v2.csv (1,023 axes, both sets). Built and committed as 3f123c9 (tests pass; on real data the new code reproduces the sandbox: Cook → Cook 0.653, k = 13.32). Next: Steven reruns steps 4–6 on the PC, then 8-2; then the F1 cut-off comparison.

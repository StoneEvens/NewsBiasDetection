# Plan 6: score the Cook et al. labelled articles

Status: done (approved 2026-10-27, built and run 2026-10-27; CKIP run by Steven on the GPU).
This file is the record of the plan; the roadmap doc "NewsBiasDetectionProgram Roadmap" only
holds the plan being worked on.

Research question (from 2026-10-27): can we tell which frames an article uses from its axis
scores? Step 8 learns frame signatures from the Cook et al. (2025) articles and step 9 applies
them to our articles, so the two sets must get bias and intensity **on the same scale**:
anything that scores them differently would be learned as "frame". Step 6 puts the Cook
articles through steps 1–5. (The frame method was chosen in a pilot: logistic regression,
each frame scored separately; see `docs/notes/frame_method_pilot.md`.)

## A. The articles

- The dataset: 353 article links from Chinese-language outlets (NTD, Epoch Times, VOA, Xinhua,
  The Paper, DW, China Daily, RFI, Reuters, NYT, BBC, RFA; 2008–2024), each labelled with the
  14 frames (column `frames`, 3.2 per article) and a train/dev/test split. Only links and
  labels are published.
- **Reused the old program's fetch** (October 2026): its database is copied to `data/cook/`
  (never committed: copyrighted text) and the fetch tool ported to `tools/` for retrying the
  failed links later. 275 usable, 3 pages too short, 75 not fetched.
- Simplified pages (148) were converted to Traditional characters with OpenCC `s2tw`
  (characters only, words unchanged), as before.
- **Duplicate removed:** one Xinhua article appears under two links (same text and labels);
  the second link is left out, with the reason in `skipped_articles.csv`.
- Labels become 14 yes/no columns; the split is kept as a column.

## B. Same scale as our articles

| Stage | Cook et al. articles | Why |
|---|---|---|
| Cleaning (step 2) | Same rules and lists, plus two lists for the Cook outlets: their names and their bylines | The extra lists are used for the Cook articles only, so steps 2–5 for our articles stay unchanged |
| Segmentation (step 3) | Same CKIP model and cache | |
| Vocabulary (step 4) | **Our vocabulary** (21,111 words), not rebuilt | One word list for both sets; words only the Cook articles use (often mainland usage) are left out, so a frame cannot be learned from mainland vs Taiwanese wording |
| Vectors, axes, word scores | Step 4's and step 5's | No GPU embedding needed |
| Scores (step 5) | Same formulas; intensity uses **our corpus's μ** | μ is part of the scale |
| Short articles | Same rule (fewer than 30 vocabulary words left out) | |

## C. Files

- `newsbias/cook.py`: the step, reusing steps 2–5's functions.
- `tools/fetch_framing_dataset.py`: ported (paths changed to `resources/framing/` and `data/cook/`).
- `resources/framing/`: the dataset file, `outlets.tsv` (link host → outlet), README with the citation.
- `resources/cleaning/media_names_cook.txt`, `byline_patterns_cook.tsv`.
- `config.yaml`: section `cook:`. `.gitignore`: `data/`.

## D. Step 6: `python run.py cook`

Writes `output/06_cook/`: `bias.npy`, `intensity.npy` (input for step 8), `docs.csv`,
`labels.csv`, `axes.csv`, `skipped_articles.csv`, `articles.jsonl.gz`, `cleaning_report.csv`,
`byline_matches.csv`, `template_passages.csv`, `examples.csv`, `coverage.csv`,
`missing_words.csv`, `axis_shift.csv`, `info.json` (see README).

## E. Decisions (confirmed 2026-10-27)

- Reuse the old fetch: copy its database into `data/cook/` and port the fetch tool for retries
- Score with our vocabulary, vectors and μ; steps 4–5 for our articles stay unchanged
- The Cook outlets' names and bylines in separate lists, applied to Cook articles only
- Remove the duplicate link (one copy of the article stays); Simplified text in Traditional
  characters only (`s2tw`), as before

## Changes found while building (2026-10-27)

1. **Byline lists drafted from the real pages.** Before building, the lists were tried on all
   275 articles and refined (Xinhua and China Daily datelines, reporter-only lines, China Daily
   bureau credits). Matches: NTD and Epoch Times datelines 121, reporter lines 88, editor lines
   69, Reuters datelines 10 and end marks 9, Xinhua and China Daily datelines 16, RFI page text
   15, plus step 2's photo-credit rule on source notes such as (路透社). The template rule also
   removed DW's copyright notice (13 articles) and The Paper's licence lines (17).
2. **Repeated headline dropped.** 17 pages (all RFI and BBC articles, one China Daily) print the
   title again as the first text line, which would count its words twice; a first line equal to
   the title (or 原標題:/題: plus the title) is dropped.
3. **Site names removed from titles** ("-新華網", "_輿論場_澎湃新聞-The Paper"), so the section
   name 輿論場 does not become a word in 16 titles.
4. **Small reuse changes:** step 3's cache handling became a shared function
   (`segment_cached`), step 2's `name_regex` takes several files, and step 5's
   `bias_intensity` can take a fixed μ. Results of steps 2–5 are unchanged.

## Outcome (2026-10-27)

- Tests: 69 passed. New: labels parsed and unknown labels refused; duplicate, short, unfetched
  and too-short articles skipped with their reasons; an article without frames kept with all 0;
  the Cook lists remove names and bylines; a repeated title line dropped; words outside our
  vocabulary not counted; bias from step 5's word scores and intensity from step 5's μ.
- **274 articles scored** × 168 axes (275 usable minus the duplicate; none too short), no
  missing values. Articles per frame: 30 (Morality) to 128 (Policy prescription), 3.18 frames
  per article. Outlets: NTD 68, Epoch Times 54, VOA 48, China Daily 19, The Paper 18, Xinhua
  17, DW 13, RFI 11, Reuters 10, NYT 6, BBC 5, RFA 4, CDT 1. Median 142 vocabulary words per
  article (lowest 69).
- **Vocabulary coverage:** 85.7% of the Cook articles' content words are in our vocabulary,
  against 90.5% for our own articles (per Cook outlet 81–89%). The words most often left out are
  有 and 不 (too common in ours, as for our articles) and mainland usage: 特朗普 (ours: 川普),
  報道 (報導), 互聯網, 芯片 (晶片), 哈里斯, 新西蘭; plus names and topics our January sample
  lacks (法輪功, 王滬寧, 中華民族, 宗教界).
- **Scale check:** per axis, the spread of the Cook articles' bias is close to ours (ratio
  median 1.02, range 0.73–1.34). The mean shift goes both ways (average −0.04, median absolute
  0.38 of our standard deviations), so there is no overall scale shift; the largest shifts are
  content: the Cook articles lean further toward unfree, authoritarian, disorder, unofficial
  (China politics and rights coverage) and their religion articles make religious|secular
  intensity 4.9 times as spread as ours.
- **Against the old program's scores** of the same 274 articles: per-axis correlation median
  0.954 for bias (lowest 0.883, new|old) and 0.934 for intensity (lowest 0.695,
  biased|unbiased). Lower than step 5's 0.994 as expected: the old run built a vocabulary from
  the Cook articles themselves, the new one uses ours, and the Cook outlets' bylines are now
  removed.

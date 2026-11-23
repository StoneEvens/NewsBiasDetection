# Plan 1: project skeleton and loading articles

Status: done (approved and built 2026-10-26). This file is the record of the plan; the
roadmap doc "NewsBiasDetectionProgram Roadmap" only holds the plan being worked on.
Later change: Plan 2 moved `axes/` to `resources/axes/`.

Creates the empty project structure and step 1, which picks the article sample from the
fetcher's database. Nothing after loading (cleaning, CKIP, axes) is in this plan.

## A. Project skeleton

```
NewsBiasDetectionProgram/
  README.md            what the project does, setup, how to run each step
  config.yaml          the only config file; all paths relative to this folder
  run.py               python run.py <step>
  requirements.txt
  .gitignore           output/, tests/, *.sqlite, caches
  newsbias/            the code: common.py plus one module per step
  axes/axes_zh.csv     the 168 Chinese axes
  axes/README.md       list of every axis file in axes/ (one folder for all axis sets)
  docs/plans/          a copy of each plan in the roadmap doc
  tests/               a small fake database and one test per step (local only, in .gitignore)
  output/01_load/ ...  results, one folder per step (never committed)
```

- Package name `newsbias`, since the project is no longer only FrameAxis.
- One cleaning behaviour: media names are always replaced (the old program's
  `names_replaced`), so there are no `<mode>` folders.
- Git: a fresh local repository, with a first commit of the skeleton. GitHub is decided later.

## B. Axis file you can swap

`axes/axes_zh.csv` holds one row per axis, converted from the old program's
`axes_zh_sample.tsv`. `config.yaml` points to it (`axes.file`), so another axis set is a
different file with the same columns. Every axis file lives in the `axes/` folder, and
`axes/README.md` lists each one: file name, number of axes, language, source and date added.

| Column | Example | Required |
|---|---|---|
| `axis_id` | `illegal|legal` | yes, unique |
| `left`, `right` | `非法/違法`, `合法` (synonyms separated by `/`) | yes |
| `label_left`, `label_right` | `illegal`, `legal` (for reading results) | no |

Step 1 doesn't use the axes; this plan only creates the file and a check that it is well
formed (columns present, ids unique, no empty poles).

## C. Step 1: `python run.py load`

- Picks the sample exactly as the fetcher does: for each month and outlet, the run that
  completed it, then the fetcher's own `usable()` check (length, Chinese, not Taigi). The
  fetcher's code is imported from `../NewsBiasDetection`, so the two programs cannot disagree.
- Setting `load.months` limits the sample (e.g. `2026-01..2026-03`; empty = all months).
- Opens `news.sqlite` read-only.

| Output in `output/01_load/` | Contents |
|---|---|
| `articles.jsonl.gz` | One line per article: id (URL), outlet, date, month, section, title, text. Input for later steps |
| `articles_meta.csv` | The same without the text, to open in Excel |
| `summary.csv` | Articles per outlet and month, and how many failed `usable()` and why |

## D. Checks

- `tests/make_fake_db.py` builds a small database with the fetcher's tables;
  `tests/test_load.py` checks the run chosen per outlet and month, and the `usable()` filter.
- On the real database: articles per outlet must equal the fetcher's own report.

## Decisions (confirmed 2026-10-26)

- Package name `newsbias`
- Article text as `articles.jsonl.gz` (not SQLite or Parquet)
- Plans also copied to `docs/plans/` in the project

## Outcome (2026-10-26)

- Built as planned. Files: `README.md`, `config.yaml`, `run.py`, `requirements.txt`,
  `.gitignore`, `newsbias/common.py`, `newsbias/axes.py`, `newsbias/load.py`,
  `axes/axes_zh.csv`, `axes/README.md`, `tests/make_fake_db.py`, `tests/test_load.py`,
  `tests/test_axes.py`.
- Tests: 7 passed (selection of runs, each of the four drop reasons, one-month filter,
  output files; axis file valid with 168 axes, and broken files are reported).
- Real database: 3,544 articles for 2026-01, 443 per outlet, none dropped. Identical to the
  fetcher's report and to every URL in its `dataset_sample.csv`.
- Small additions beyond the plan: `summary.csv` also records the run used per outlet and
  month; the step stops with a clear message if the fetcher's `usable()` rules ever change
  in a way this step's drop reasons don't match.

## Plan 1b: per-month sampling of articles and labels (added 21 Nov)

An extension of step 1 (and one matching setting in step 8-1), recorded here rather than as a plan of its own. It adds settings, not fixed numbers: which months, how many articles per month and how many labels per month are all chosen in `config.yaml`, and changing them needs a rerun, not a new plan.

| Setting | What it does |
|---|---|
| `load.months` | Months to read (`"2026-01"`, `"2026-01..2026-03"`, or null for all collected) |
| `load.per_month` | At most this many articles per month, split equally across outlets (null = all) |
| `load.full_months` | Months kept whole even when `per_month` is set |
| `load.seed` | Fixed random order per month and outlet; a larger `per_month` keeps every article chosen before |
| `llm_labels.per_month` | Our articles labelled per month, equal per outlet, already-labelled ones first (null = the old `sample_size`) |

The numbers below (January whole, 1,000 per month, 1,000 labels per month) are the settings used for the 21 Nov run, not part of the method.

### Outcome (21 Nov)

Done; code committed as 971fc78 on `framing-analysis` (`load.per_month`, `load.full_months`,
`llm_labels.per_month`). 12,424 articles scored (January whole, February-October about 1,000
each; articles with fewer than 30 vocabulary words left out), vocabulary 42,150 words; 9,850
labelled. Design B with today's 168 axes: 0.900 / 0.670 on 1,000 labels -> 0.918 / 0.689 on 9,850
(mean AUC / micro-F1). January's results are kept in `output_2026-01/`. The rest of the about
35,000 articles follows later. The sections below are the plan as approved and run.

**Status: approved (21 Nov).** Extend the corpus from January to January–October 2026: January stays whole (3,514 articles), February–October add 1,000 each (125 per outlet), 12,514 in all. Label 1,000 per month, 10,000 in all. Both the axis selection (Plan 4b: how many axes the frame set can afford) and topic option 2 (within-topic essences need articles in every topic × frame cell) are limited by labelled articles; ten months also make the essences less tied to January's news. The rest of the about 35,000 articles follows later.

### What is in the database

The collector's database has about 35,000 sampled articles: January 6,342 (runs redone), February 3,200, the other months 3,424–3,544. Step 1 already reads every month (`load.months: null`); it only lacks a per-month cap.

### Changes

- **Step 1** gains `load.per_month` (empty = every article) and `load.full_months` (months kept whole; `["2026-01"]`). In the other months it takes per_month ÷ 8 articles per outlet, in a seeded random order fixed per month and outlet, so a larger per_month later keeps every article chosen now.
- **Step 8-1** gains `llm_labels.per_month` (empty = the old outlet-only sample): per month and outlet, articles already labelled come first (from `labels_ours.csv`), then a seeded random draw. So January's sample is exactly our 1,000 labelled articles, and their labels, topics and language-model answers come from the caches; only the 9,000 new articles are labelled. January's other 2,514 stay unlabelled for now.
- **Today's results are kept:** `output/` is copied to `output_2026-01/` before the rerun (about 314 MB), so the reports and Plan 4b can be compared with the new run.
- Steps 2–7 and 8-2 need no code changes. The vocabulary is rebuilt from the 12,514 articles, so every axis score changes, Cook's articles are rescored (step 6), and the axis selection (`tools/select_axes.py`) is rerun.

### Runs (Steven, on the PC)

1. `python run.py load` → `clean` → `segment` (CKIP, GPU) → `embed` (GPU) → `score` → `cook` → `topics` (local model, about 80 minutes for 10,000) → `llm_labels` (Qwen + Gemma, about 9,000 new articles) → `frames`.
2. `python tools/select_axes.py embed` (new pole words, if any) → `select`.

### Then

Learning curves, axis selection and topic option 2 at 1,000, 3,000 and 10,000 labelled articles (nested), to see how the number of labels changes them. Label the rest only if the curves still rise at 10,000.

**Run (21 Nov):** 12,424 articles scored (articles with fewer than 30 vocabulary words left out), vocabulary 42,150 words; 9,850 labelled (January's 1,000 unchanged, February–October 979–990 each). Design B with today's 168 axes: 0.900 / 0.670 on 1,000 → 0.918 / 0.689 on 9,850 (mean AUC / micro-F1). Bug found and fixed: `tools/select_axes.py` cached the articles' axis scores under a key built from the axes only, so the first `select` reused January's scores; the key now includes the vocabulary and the article list. Results by number of labelled articles: Plan 4b.

### Decisions for 1b

- [x] January kept whole (3,514); February–October 1,000 each, 125 per outlet, seeded and nested (agreed 21 Nov)
- [x] Label 1,000 per month; January's = our 1,000 labelled articles (agreed 21 Nov)
- [x] Copy today's `output/` to `output_2026-01/` before the rerun (agreed 21 Nov)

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

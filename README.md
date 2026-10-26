# NewsBiasDetectionProgram

Measures how Taiwanese news outlets frame the news, using FrameAxis (Kwak et al. 2021) on
Traditional Chinese text. The articles come from the fetcher project, NewsBiasDetection, which
must sit in the same parent folder:

```
<parent folder>/
  NewsBiasDetection/          the fetcher: collects articles into news.sqlite
  NewsBiasDetectionProgram/   this project: analyses them
```

The program is being rebuilt step by step. Each step is planned before it is built; the plans
are in [`docs/plans/`](docs/plans/).

## Setup

```
cd NewsBiasDetectionProgram
pip install -r requirements.txt
```

This also installs the fetcher's requirements, because step 1 imports the fetcher's code.

## Steps

Run each step from this folder. Each writes to its own folder in `output/`.

| # | Command | Output folder | What it does |
|---|---|---|---|
| 1 | `python run.py load` | `output/01_load/` | Picks the article sample from the fetcher's database |

### Step 1: load

Picks the sample exactly as the fetcher's report does: for every month and outlet, the run
that completed it (else the latest run that included the outlet), then only the articles that
pass the fetcher's `usable()` check (long enough, has a title, Mandarin Chinese, not Taigi).
Nothing is downloaded; the database is opened read-only. To add articles, run the fetcher,
then run this step again.

| File | Contents |
|---|---|
| `articles.jsonl.gz` | One line per article: `doc_id` (URL), `outlet`, `month`, `pub_day`, `section`, `title`, `text`, `n_chars`, `run_id`. Input for the next steps |
| `articles_meta.csv` | The same without the text, to open in Excel |
| `summary.csv` | Per outlet and month: the run used, articles sampled, kept, and left out per reason (`dropped_too_short`, `dropped_no_title`, `dropped_not_chinese`, `dropped_taigi`) |

## Settings (`config.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `fetcher.dir` | `../NewsBiasDetection` | The fetcher's folder; its code decides which articles are usable |
| `fetcher.database` | `../NewsBiasDetection/news.sqlite` | Its database, opened read-only |
| `output_dir` | `output` | Where results go. Use another folder (e.g. `output_politics`) to keep an experiment separate |
| `axes.file` | `axes/axes_zh.csv` | The axis set; see [`axes/README.md`](axes/README.md) |
| `load.months` | `null` (all) | `"2026-01"` or `"2026-01..2026-03"` |

## Project layout

```
config.yaml        settings (paths relative to this folder)
run.py             python run.py <step>
newsbias/          the code: common.py, axes.py, and one module per step (load.py, ...)
axes/              axis files and their list (README.md)
docs/plans/        the plan behind each step
tests/             fake data and tests (local only, not in git): python -m pytest tests
output/            results, one folder per step (not in git: contains article text)
```

## Tests

```
python -m pytest tests
```

The tests build a small fake database (`tests/make_fake_db.py`) that exercises every selection
rule, and check every axis file in `axes/`. They need the fetcher folder next to this one.

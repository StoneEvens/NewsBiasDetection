# Plan 5: bias and intensity per article and axis

Status: done (approved and built 2026-10-26). This file is the record of the plan; the roadmap
doc "NewsBiasDetectionProgram Roadmap" only holds the plan being worked on.

Step 5 gives every article two numbers on every axis: **bias** (which pole its words lean
toward) and **intensity** (how strongly its words lean, either way). These are FrameAxis's
microframe scores (Kwak et al. 2021), computed exactly as in the old program. Outlets are
compared in step 6; this step only scores.

## A. The calculation

For article d, axis a, and the article's vocabulary words w with counts f(w):

```
s(w, a)         = cos(v_w, a)
bias(d, a)      = sum_w f(w) s(w, a) / sum_w f(w)
intensity(d, a) = sum_w f(w) (s(w, a) - mu(a))^2 / sum_w f(w),   mu(a) = mean of bias(d, a) over all articles
```

- **Word score s:** how closely a word points toward the right pole (+) or the left pole (−),
  from step 4's vectors.
- **Bias:** the article's average word score, each word counted as often as it occurs.
  Positive means the article leans toward the right pole.
- **Intensity:** how far the article's words sit from the corpus's typical score, squared so
  both directions count.
- **Baseline mu:** the mean of all articles' bias (each article counts once), as in the old
  program. The paper's text describes pooling all words of the corpus instead, which lets long
  articles count more; the old definition is kept so results stay comparable.

Scores are absolute cosine values; making them comparable across axes (d, z) is step 6's job.

## B. Files

- `newsbias/score.py`: the step, all articles at once with matrix products (seconds; no GPU).
- No new settings.

## C. Step 5: `python run.py score`

Reads `output/04_embed/`; writes `output/05_score/`:

| File | Contents |
|---|---|
| `bias.npy`, `intensity.npy` | Article × axis scores. Rows follow `docs.csv`, columns `axes.csv`. Input for step 6 |
| `docs.csv`, `axes.csv` | Row and column labels (copied from step 4) |
| `corpus_mean.npy` | mu for every axis |
| `word_scores.npy` | s(w, a) for every vocabulary word and axis, for step 6's word contributions |
| `axis_summary.csv` | Per axis: mean, spread, lowest and highest article bias and intensity |
| `info.json` | Model, axis file and its checksum, vocabulary size, article count |

## D. Decisions (confirmed 2026-10-26)

- Formulas as in the old program, with mu = mean of article bias
- No CSV copies of the raw scores (they are not read directly; step 6 summarizes them)

## Outcome (2026-10-26)

- Tests: 64 passed. New: the matrix calculation equals a word-by-word loop for bias, mu and
  intensity; a right-pole word scores positive, a left-pole word negative, a neutral word 0;
  an article of right-pole words has positive bias; intensity is never negative.
- Real run (no GPU, under a second): 3,514 articles × 168 axes, no missing or infinite values.
  Bias varies across articles by a median of 0.0119 per axis (standard deviation); median
  intensity 0.0027.
- Against the old program's Chinese-axis scores for the 3,513 articles both have: per-axis
  correlation across articles median 0.994 for bias (lowest 0.957, complete|incomplete) and
  0.994 for intensity (lowest 0.841, clean|dirty). Outlet differences (each outlet's mean minus
  the mean of outlets, over all outlet × axis cells) correlate 0.997 for bias and 0.990 for
  intensity. Not exactly 1 because step 4 now drops digit and Latin-only words.
- Small addition: intensity is clipped at 0, because rounding in the fast formula can leave
  values like -1e-12 where the true value is 0.

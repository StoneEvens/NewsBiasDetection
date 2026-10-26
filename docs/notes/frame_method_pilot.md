# Pilot: how to get frames from axis scores (2026-10-27)

Research question: can we tell which frames an article uses from its axis scores (microframes)?
This pilot compared ways of building a frame **signature** (one direction in the 168-axis space
per frame) and of **scoring** an article against the signatures, before any of it is built.

**Decision (Steven, 2026-10-27): logistic regression signatures, scored separately.** The other
methods are recorded here so they can be built and compared later; the frame step should keep
the signature and scoring method as settings.

## Data and setup

- The old program's scores for the Cook et al. (2025) Chinese news framing dataset:
  `NewsBiasDetectionProgramBackup/output_framing/03_score/names_replaced/bias.npy`, 277 of the
  353 labelled articles (the ones fetched), 168 Chinese axes, bias only. Labels from
  `framing/chinese_news_framing_dataset.csv` (column `frames`); 14 frames, 3.2 frames per article
  on average, 31 (Morality) to 129 (Policy prescription) articles per frame.
- Every axis standardized (mean 0, sd 1) on the training articles of each fold.
- 5-fold cross-validation repeated 5 times; metric = AUC per frame, averaged over the 14 frames.
  AUC = the chance that a random article with the frame scores above a random article without
  it (0.5 = no information, 1 = perfect); it ignores the scale of the scores, so methods on
  different scales can be compared.
- Script: `docs/notes/frame_method_pilot.py` (reads the backup folder; run with the VM venv).
- Caveats: old scores (vocabulary still had digit and Latin-only words), bias only, no topic
  grouping, logistic C fixed at 0.05. The numbers will shift once the Cook et al. articles go
  through the new pipeline.

## Signatures

| Signature | What it is | Read as |
|---|---|---|
| Mean difference | mean of frame articles minus mean of the rest, axis by axis | where frame articles sit; easy to read, but correlated axes count many times and co-occurring frames mix in |
| Shrinkage LDA | mean difference corrected for how the axes correlate (`LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`) | "frame mean minus rest, duplicated axes counted once" |
| Logistic regression | weights fitted jointly to separate frame from rest (L2, C = 0.05) | best separator; weights are read as a group, single weights can flip sign |

## Scoring

- **Separate:** each frame on its own: "compared with a typical article, how far does this
  article lean in frame k's direction?" (projection on the signature; after calibration on the
  labels, "how likely a coder would tick frame k"). Scores do not add up; an article can score
  high on several frames. Like 14 gauges of a blood test.
- **Joint:** article scores ≈ c1·signature1 + … + c14·signature14 + residual (least squares);
  frames compete to explain the article. Like a pie chart with a leftover slice.
- **Joint, weights ≥ 0:** the same with non-negative c (NNLS), so c reads as a share.

## Results

Average AUC over the 14 frames:

| Signature | Separate | Joint | Joint, weights ≥ 0 |
|---|---|---|---|
| Mean difference | 0.73 | 0.68 | 0.71 |
| Shrinkage LDA | **0.85** | 0.80 | 0.81 |
| Logistic regression | **0.85** | 0.77 | 0.79 |

| Signature | Overlap between frames (median absolute cosine) | Share of an article's scores the frames explain (joint, weights ≥ 0, median) |
|---|---|---|
| Mean difference | 0.53 (Fairness vs Policy prescription 0.92) | 72% |
| Shrinkage LDA | 0.09 | 2% |
| Logistic regression | 0.12 | 14% |

For reference: 14 random directions explain 4%; the first principal component of the axis
scores alone holds 40% of their variance, and 9 of the 14 mean-difference signatures lie
mostly along it (cosine 0.8–0.93).

Per frame (first run; separate and joint use the same folds):

| Frame | Articles | Mean diff., separate | Logistic, separate | Mean diff., joint | Mean diff., joint ≥ 0 |
|---|---|---|---|---|---|
| Capacity and resources | 77 | 0.70 | 0.82 | 0.60 | 0.62 |
| Crime and punishment | 72 | 0.80 | 0.90 | 0.75 | 0.79 |
| Cultural identity | 39 | 0.81 | 0.87 | 0.76 | 0.79 |
| Economic | 88 | 0.72 | 0.87 | 0.70 | 0.71 |
| External regulation and reputation | 96 | 0.76 | 0.94 | 0.75 | 0.78 |
| Fairness and equality | 36 | 0.73 | 0.81 | 0.70 | 0.73 |
| Health and safety | 44 | 0.77 | 0.92 | 0.75 | 0.80 |
| Legality, constitutionality and jurisprudence | 56 | 0.63 | 0.70 | 0.58 | 0.60 |
| Morality | 31 | 0.71 | 0.90 | 0.80 | 0.80 |
| Policy prescription and evaluation | 129 | 0.69 | 0.79 | 0.65 | 0.66 |
| Political | 35 | 0.83 | 0.93 | 0.74 | 0.83 |
| Public opinion | 36 | 0.69 | 0.76 | 0.48 | 0.55 |
| Quality of life | 54 | 0.64 | 0.77 | 0.62 | 0.60 |
| Security and defense | 87 | 0.76 | 0.86 | 0.64 | 0.64 |

## What it means

- Separate scoring beats the joint breakdown for every signature type.
- Signatures that separate frames well (LDA, logistic) are small, distinct directions that
  explain little of an article's scores; signatures that explain a lot (mean difference) mostly
  follow one direction all articles share (general tone, negation words), not the frames. So the
  residual of a joint breakdown is not "how much of the article is not framing": most of an
  article's axis profile comes from topic, tone and style, and the frame information sits in a
  few narrow directions.
- If the joint breakdown is built later as a description, remove the shared direction first
  (for example the first principal component), or its shares and residual mostly reflect it.

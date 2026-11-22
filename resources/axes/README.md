# Axis files

Every axis set the project can use lives in this folder (`resources/axes/`). `config.yaml` picks one with
`axes.file`; to try another set, add its file here, list it below, and change that setting.

## Format

A CSV file (UTF-8), one row per axis:

| Column | Required | Meaning |
|---|---|---|
| `axis_id` | yes | Unique name, e.g. `illegal|legal` |
| `left`, `right` | yes | The two pole words. Synonyms are separated by `/`, e.g. `非法/違法` |
| `label_left`, `label_right` | no | Readable names for the poles, e.g. English |

A positive score on an axis means "closer to the `right` pole". `python -m pytest tests` checks
every file in this folder (columns present, ids unique, no empty pole, no word on both poles).

## Files

| File | Axes | Language | Source | Added |
|---|---|---|---|---|
| `axes_zh.csv` | 168 | Traditional Chinese, English labels | Chinese translations of a sample of the WordNet antonym pairs used by FrameAxis (Kwak et al. 2021); converted from the old program's `axes_zh_sample.tsv` | 2026-10-26 |

## Hand decisions: `axis_decisions.csv`

Written by `python tools/prepare_axes.py confirm --from <reviewed file>`; one row per decided axis:
`axis_id, left, right, decision, note`, where decision is `frame` (frame and description sets),
`description` (description set only) or `drop`. Confirmed axes (frame or description) survive every
rerun of the axis preparation tool: they are never merged into another axis or dropped, and new
candidates are listed in `output/axis_preparation/to_review.csv`. `write --sets` turns the decisions
into `axes_zh_frame.csv` and `axes_zh_description.csv`. If you edit a reviewed CSV in Excel, save it
as "CSV UTF-8".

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

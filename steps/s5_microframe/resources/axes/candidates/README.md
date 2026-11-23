# Candidate antonym lists (axis preparation)

Large antonym lists that a revised axis set is selected from. Files here are **inputs only**:
the pipeline never reads this folder directly. The axis preparation tool (tools/axis_preparation/prepare_axes.py) writes the chosen axes as a
normal axis file in `steps/s5_microframe/resources/axes/` (format: see `../README.md`), and `config.yaml`
(`axes.file`) picks which axis file steps 4-8 use.

## Files

| File | Pairs | Language | Source | Added |
|---|---|---|---|---|
| `candidates_zh_tw.xlsx` (sheet `moe_axes_deduplicated`) | 7,430 | Traditional Chinese | Antonym pairs from the Ministry of Education (教育部) dictionaries, already deduplicated by meaning (sheet name); found by a co-worker. **To confirm:** exact dictionary, licence terms, and how the deduplication was done | 2026-11-20 |

Record for each file where it comes from, its language, and any licence terms.

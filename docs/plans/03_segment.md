# Plan 3: word segmentation (CKIP)

Status: done (approved and built 2026-10-26; real run by Steven on the RTX 3080). This file
is the record of the plan; the roadmap doc "NewsBiasDetectionProgram Roadmap" only holds the
plan being worked on.

Step 3 splits each cleaned article into words with CKIP and tidies the word list. Choosing
which words count (stopwords, rare words) stays in step 4, so this step's output is the full
word sequence of every article.

## A. What happens to each article

1. **Segment** the title and text together (title first, on its own line) with CKIP
   `bert-base` on the GPU, the model the old program used (ckiplab/bert-base-chinese-ws,
   trained by CKIP Lab at Academia Sinica for Traditional Chinese). Long sentences are split
   at CKIP's length limit automatically, so nothing is lost.
2. **Tidy the words:**
   - drop the placeholder `outletname`; when CKIP glues it to a symbol or number
     (`/outletname`, `outletname2026`) or splits it (`outlet` + `name`), repair it first and
     keep the rest only if it is a word;
   - lowercase Latin letters and remove spaces inside words;
   - keep only words that contain a Chinese character or a Latin letter, which drops
     punctuation and bare numbers (as the old program did).

Single-character words (好, 壞, 惡) are kept; they carry meaning in Chinese.

## B. Rerunning only what changed

Each article's raw CKIP output is stored with a fingerprint of the exact text given to CKIP
and the model. The tidy-up is applied after the cache, so changing it never needs CKIP.

| Situation | What step 3 does |
|---|---|
| Nothing changed | Reuses every article; CKIP is not even loaded |
| New articles collected | Segments only the new ones |
| A cleaning list or setting changed (step 2 rerun) | Segments only the articles whose cleaned text changed |
| Switching a setting back | Nothing: old entries stay in the cache |
| CKIP model changed | Segments everything |
| Interrupted run | Continues from the last saved batch (every 500 articles) |

## C. Files

- `newsbias/segment.py`: the step. `config.yaml` gets a `segmentation:` section: `backend`
  (`ckip`; `whitespace` for the tests), `model` (`bert-base`), `device` (0), `batch_size`
  (32), `include_title` (true), `chunk_size` (500), `examples_per_outlet` (5).
- `requirements.txt`: `ckip-transformers`, `torch` (README: install the CUDA build).

## D. Step 3: `python run.py segment`

Reads `output/02_clean/articles.jsonl.gz`; writes `output/03_segment/`:

| File | Contents |
|---|---|
| `articles.jsonl.gz` | One line per article: `doc_id`, `outlet`, `month`, `tokens`. Input for step 4 |
| `cache/` | Stored CKIP output with fingerprints (`segments.jsonl.gz`) |
| `summary.csv` | Per outlet: articles, words, distinct words, words per article, placeholders dropped and repaired |
| `examples.csv` | 5 articles per outlet: cleaned text and its words separated by ` / ` |

## E. Decisions (confirmed 2026-10-26)

- CKIP `bert-base`, title and text segmented together
- Keep only words with a Chinese character or Latin letter; keep single characters;
  lowercase Latin
- Per-article cache that reruns only changed articles

## Outcome (2026-10-26)

- Tests: 45 passed (the earlier 35, plus the tidy-up rules and the cache: first run, rerun
  reuses everything, only changed and new articles resegmented, switching back costs
  nothing, model change resegments everything, interrupted run continues). Run with the
  `whitespace` backend, so no GPU is needed.
- Real run (Steven, RTX 3080): 3,544 articles in 12.3 minutes (estimate was 5–10). A rerun
  takes 0.1 minutes: all 3,544 reused, CKIP not loaded.
- Result: 1,253,034 words, 312–390 per article on average (CNA lowest, TVBS highest);
  no article empty; no word contains `outletname`. Placeholders dropped per outlet equal
  step 2's names replaced exactly (e.g. CNA 84); 14 were glued and repaired.
- Against the old program's CKIP output for the same 3,544 articles (bylines and
  placeholders removed from the old output): 99.95% of the new words appear in the same
  place (99.87–100% per outlet). The differences are small splitting changes next to text
  that step 2 removed, e.g. 高雄市長 → 高雄/市長, 台美 → 台/美.
- Notes for step 4: words that mix digits and characters stay distinct (`2026年`, `15日`,
  `18a`), and Latin names are separate words (`donald`, `trump`); the most frequent words
  are function words (的, 在, 是, 與), as expected before stopwords.

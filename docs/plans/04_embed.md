# Plan 4: vocabulary and word vectors

Status: done (approved and built 2026-10-26; GPU run by Steven on the RTX 3080). This file is
the record of the plan; the roadmap doc "NewsBiasDetectionProgram Roadmap" only holds the plan
being worked on.

Step 4 decides which words the analysis uses (the vocabulary), counts them in every article,
and turns every vocabulary word and every axis pole word into a vector with
Qwen3-Embedding-4B, the model the old program used. The axis vectors are built from the pole
vectors. Step 5 then only multiplies.

## A. Vocabulary: which words count

Applied to step 3's words, in this order:

| Rule | Old program |
|---|---|
| Drop stopwords (`resources/stopwords/zh_tw_stopwords.txt`: function words, pronouns, reporting verbs, time words; `custom_stopwords.txt`: 6 byline words). Evaluative words (好, 壞, 支持, 反對) are deliberately not stopwords | same lists |
| **New:** drop words containing a digit (dates and counts: `2026年`, `1月`, `15日`, `第2`, `3萬`) | kept |
| **New:** drop words with no Chinese character (`ai`, `google`, `trump`, single letters); mixed words stay (`cp值`, `po文`) | kept |
| **New:** words in `resources/stopwords/keep_words.txt` (`f-16`, `f-35`, `covid-19`, `g7` ...) are exempt from the two rules above | – |
| Keep words found in at least 3 articles and at most 50% of articles | same |
| Leave out articles with fewer than 30 vocabulary words | same |

Why drop Latin-only words: multilingual models group words of the same language together, so
English words scored on Chinese axes may sit off to one side for that reason alone, and their
share differs by outlet (CNA 1.7%, PTS 0.8%). Why drop digit words: dates and counts carry no
framing, each date is a separate word, and their share differs by outlet (CNA 2.8%, TVBS 1.7%),
which would show up as a style difference. The keep-list exempts the few meaningful digit and
Latin terms (96 non-date digit words were 0.07% of all words); their language-grouping risk is
accepted because they are rare. All limits and both rules are settings (`vocabulary:`).

## B. Word vectors

- Model `Qwen/Qwen3-Embedding-4B` in bfloat16 on the GPU (about 9.7 GB); an 8-bit option is
  kept for less memory.
- Every vocabulary word and every pole word in the axis file (synonyms separately) is embedded.
- Vectors are cached per model and settings (`vectors/Qwen__Qwen3-Embedding-4B_bfloat16/`);
  only words not yet in the cache are embedded, and the model is not loaded when none are.
- Axis vector = mean of the right pole's synonym vectors minus the mean of the left pole's,
  scaled to length 1. A positive score in step 5 means "closer to the right pole".
- The cache was built fresh, so every result comes from this code.

## C. Files

- `resources/stopwords/`: the two stopword lists copied unchanged from the old program (header
  of `custom_stopwords.txt` updated), and the new `keep_words.txt`.
- `newsbias/vocab.py` (part A), `newsbias/embed.py` (part B), run by `python run.py embed`.
- `config.yaml`: sections `vocabulary:` and `embedding:`.
- `requirements.txt`: `scipy`, `sentence-transformers`, `transformers>=4.51`.

## D. Step 4: `python run.py embed`

Reads `output/03_segment/articles.jsonl.gz` and the axis file; writes `output/04_embed/`:

| File | Contents |
|---|---|
| `vocabulary.csv`, `vocabulary.txt` | Every vocabulary word: articles, total count |
| `doc_term.npz`, `docs.csv` | Article × word counts; rows follow `docs.csv`, columns `vocabulary.txt`. Input for step 5 |
| `skipped_articles.csv` | Articles left out as too short |
| `vectors/<model>/` | The vector cache |
| `axes.csv`, `axis_vectors.npy` | The axes in use and their vectors. Input for step 5 |
| `axis_words.csv` | Per axis: pole similarity and the 10 vocabulary words furthest toward each end |
| `outlet_words.csv` | Words one outlet uses in at least 10% of its articles, other outlets in at most 1% |

## E. Decisions (confirmed 2026-10-26)

- Stopword lists moved to `resources/stopwords/`, unchanged
- Drop words containing a digit, with a keep-list exempt from both drop rules
- Drop words with no Chinese character (mixed words stay)
- Vocabulary limits: at least 3 articles, at most 50%; skip articles with fewer than 30
  vocabulary words; all settings in `config.yaml`
- Qwen3-Embedding-4B in bfloat16, vector cache built fresh

## Changes found while building (2026-10-26)

1. **Loading fix.** The first GPU run failed while loading the model (`memory allocation …
   failed`, main memory). Newer `transformers` versions renamed `torch_dtype` to `dtype` and may
   ignore the old name, loading 16 GB in float32 instead of 8 GB in bfloat16. The loader now
   uses the name the installed version understands, logs the versions, and loads the weights
   straight onto the GPU when `accelerate` is installed. Steven also freed memory (at least
   16 GB available); the next run succeeded.
2. **Vector cache: copied, then deleted; built fresh as planned.** A misunderstanding (copying
   the model was meant, not the vectors) led to copying the old program's vector cache; Steven
   chose to delete it. The model files were never separate: both programs load
   Qwen3-Embedding-4B from the shared Hugging Face download folder.

## Outcome (2026-10-26)

- Tests: 62 passed (vocabulary rules and switches, frequency limits, short articles; vector
  cache embeds only new words; axis vector = right minus left with synonyms averaged, unit
  length), with fixed random vectors instead of the GPU model.
- Vocabulary: 21,111 words. Of all word uses, stopwords were 26.8%, digit words 1.6%,
  Latin-only words 1.4%. Only 有 and 不 appear in more than half of the articles. 30 articles
  left out with fewer than 30 vocabulary words; 3,514 kept.
- `outlet_words.csv` is empty: no word is common in one outlet and rare in all others, so no
  bylines or names slipped through steps 2–3.
- Vectors: 21,208 strings (vocabulary and 355 pole words) embedded fresh. Against the old
  program's cache for the 21,206 words both hold, cosine similarity is at least 0.9989
  (median 1.0000): the fresh build reproduces the old vectors.
- Axes: 168 unit vectors; pole similarity median 0.70 (lowest inferior|superior 0.49, highest
  able|unable 0.87). Most axes read as labelled in `axis_words.csv` (和平 → 戰爭, 現代 → 傳統).
- **Finding for later: negation axes.** 45 of the 168 axes pair a word with its negation
  (民主 | 不民主, 信任 | 不信任, 健康 | 不健康). In 34 of them, most of the 10 words at the
  negated end are any word starting with 不/非/無/未/違/反 (不人道, 不妥, 不均, 不法), so these
  axes partly measure how often an article uses negated words, not the concept. This comes from
  the axis file (the old program used the same axes), not the code; a revised axis file in
  `resources/axes/` is the remedy, to be planned separately.

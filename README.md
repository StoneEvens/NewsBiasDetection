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
Steps 3 and 4 run on the GPU (CKIP, Qwen3-Embedding), which needs the CUDA build of PyTorch. If `pip` installed the
CPU build, replace it with the command from [pytorch.org](https://pytorch.org/get-started/locally/)
for your CUDA version, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`.

## Steps

Run each step from this folder. Each writes to its own folder in `output/`.

| # | Command | Output folder | What it does |
|---|---|---|---|
| 1 | `python run.py load` | `output/01_load/` | Picks the article sample from the fetcher's database |
| 2 | `python run.py clean` | `output/02_clean/` | Removes bylines and repeated outlet templates, replaces media names |
| 3 | `python run.py segment` | `output/03_segment/` | Splits the articles into words with CKIP (GPU) |
| 4 | `python run.py embed` | `output/04_embed/` | Builds the vocabulary, embeds the words and axis poles (Qwen3-Embedding, GPU), makes the axis vectors |
| 5 | `python run.py score` | `output/05_score/` | Bias and intensity of every article on every axis |
| 6 | `python run.py cook` | `output/06_cook/` | Scores the Cook et al. labelled articles on the same scale as ours (CKIP, GPU) |
| 7 | `python run.py topics` | `output/07_topics/` | One topic per article for both sets, from a local language model in LM Studio |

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

### Step 2: clean

Removes text that comes from the outlet's page rather than its reporting, because it contains
exactly the words the axes measure (暴力, 風險, 傷害, 自由 ...). On the plain text, before word
segmentation, for every article in this order:

1. **Normalize**: Unicode NFKC (full-width letters and brackets become half-width), URLs
   removed, spaces collapsed.
2. **Bylines, datelines, photo credits, and page notices** (reprint notices, outlet
   reminders such as 三立新聞網提醒您, hotline lines, audio-player labels): every match of a
   pattern in `resources/cleaning/byline_patterns.tsv` is deleted. This is text that
   differs in every article, so the template rule can't catch it.
3. **Repeated templates**: a passage with at least 12 Chinese characters that appears in at
   least 5 articles of the **same outlet** is deleted (both numbers are settings). Latin
   letters, digits and punctuation don't count toward the length, so a name gloss such as
   `美國總統川普(Donald Trump)` is not mistaken for a template. Passages shared across outlets,
   such as quotes, are kept.
4. **Media names** in `resources/cleaning/media_names.txt` become the placeholder word
   `outletname`, which the segmentation step drops, so names never reach the analysis.

Titles get steps 1 and 4 only. Deleted text becomes a space. After changing a list or a
setting, run `clean` again and every step after it.

| File | Contents |
|---|---|
| `articles.jsonl.gz` | Step 1's fields with the cleaned `title` and `text` (`n_chars` = cleaned length, `n_chars_raw` = before). Input for the next step |
| `summary.csv` | Per outlet: characters before and after, share removed as bylines and as templates, articles with templates, names replaced |
| `byline_matches.csv` | Per pattern and outlet: matches and up to five examples. Check new patterns here |
| `template_passages.csv` | Per outlet: each removed passage, in how many articles, and its notice types. **Review this file** |
| `template_usage.csv` | Per outlet: how many articles carry each notice type (crisis hotline, investment risk, ...) |
| `examples.csv` | Five random articles per outlet, title and text before and after |

### Step 3: segment

Splits every cleaned article (title and text together, title first) into words with CKIP
(`ckiplab/bert-base-chinese-ws`, CKIP Lab, Academia Sinica). Then the words are tidied: the
placeholder `outletname` is dropped (repaired first when CKIP glued it to a symbol or number,
or split it), Latin letters are lowercased, and only words with a Chinese character or a Latin
letter are kept, so punctuation and bare numbers go. Single-character words stay. Stopwords
and rare words are handled in step 4.

**Reruns are cheap.** Each article's CKIP output is cached under a fingerprint of the exact
text given to CKIP and the model. A rerun segments only new articles and articles whose cleaned
text changed (e.g. after editing a cleaning list); a model change segments everything. The
cache is saved every 500 articles, so an interrupted run continues where it stopped. The first
run takes about 5–10 minutes for 3,544 articles on an RTX 3080.

| File | Contents |
|---|---|
| `articles.jsonl.gz` | One line per article: `doc_id`, `outlet`, `month`, `tokens` (the word list). Input for the next step |
| `cache/` | Stored CKIP output with fingerprints. Delete it to force a full rerun |
| `summary.csv` | Per outlet: articles, words, distinct words, words per article, placeholders dropped and repaired |
| `examples.csv` | Five random articles per outlet: the text and its words separated by ` / ` |

### Step 4: embed

**Vocabulary.** From step 3's words: stopwords are dropped
(`resources/stopwords/zh_tw_stopwords.txt`, `custom_stopwords.txt`), then words containing a
digit (dates and counts such as `2026年`, `15日`) and words without a Chinese character (`ai`,
`trump`; mixed words like `cp值` stay). Words in `resources/stopwords/keep_words.txt` (e.g.
`f-16`, `covid-19`) are exempt from those two rules. A word must then appear in at least 3
articles and at most half of them. Articles with fewer than 30 vocabulary words are left out.
Every limit and rule is a setting in the `vocabulary:` section.

**Vectors.** Every vocabulary word and every axis pole word is embedded with
`Qwen/Qwen3-Embedding-4B` in bfloat16 on the GPU (about 9.7 GB). The vectors are cached per
model in `vectors/`, so a rerun embeds only words not seen before. Each axis vector is the mean
of the right pole's synonym vectors minus the mean of the left pole's, scaled to length 1, so a
positive score means "closer to the right pole".

| File | Contents |
|---|---|
| `vocabulary.csv`, `vocabulary.txt` | The vocabulary: each word, the articles it appears in, its total count |
| `doc_term.npz`, `docs.csv` | Article × word counts; rows follow `docs.csv` (`doc_id`, `outlet`, `month`, `words`), columns follow `vocabulary.txt`. Input for step 5 |
| `skipped_articles.csv` | Articles left out as too short |
| `vectors/<model>/` | The vector cache. Delete it to embed everything again |
| `axes.csv`, `axis_vectors.npy` | The axes in use and their vectors (rows match). Input for step 5 |
| `axis_words.csv` | **Review:** for every axis, how similar its two poles are and the 10 vocabulary words furthest toward each end. Shows whether an axis measures what its label says |
| `outlet_words.csv` | **Review:** words one outlet uses in at least 10% of its articles but other outlets in at most 1%. Usually missed bylines or names: add them to `custom_stopwords.txt` or the cleaning lists |

### Step 5: score

FrameAxis microframe scores (Kwak et al. 2021) for every article on every axis. With word
score s(w, a) = cosine of the word's vector and the axis vector, and f(w) the word's count in
the article:

- **bias** = sum f(w)·s(w, a) / sum f(w): the article's average word score. Positive = its
  words lean toward the axis's right pole.
- **intensity** = sum f(w)·(s(w, a) − μ(a))² / sum f(w): how strongly its words lean, either
  way, around the corpus baseline μ(a) = the mean bias of all articles.

Scores are raw cosine values (small numbers). No GPU needed; the step takes seconds.

| File | Contents |
|---|---|
| `bias.npy`, `intensity.npy` | Article × axis scores; rows follow `docs.csv`, columns follow `axes.csv`. Input for step 6 |
| `docs.csv`, `axes.csv` | Row and column labels |
| `corpus_mean.npy` | μ for every axis |
| `word_scores.npy` | s(w, a) for every vocabulary word (rows follow `04_embed/vocabulary.txt`) and axis |
| `axis_summary.csv` | Per axis: mean, spread, lowest and highest bias and intensity |
| `info.json` | What produced the scores: model, axis file and checksum, vocabulary size, article count |

### Step 6: cook

Scores the labelled articles of the Cook et al. (2025) Chinese news framing dataset
([`resources/framing/`](resources/framing/README.md): 353 links, 14 frames) so that steps 8-9
can learn frame signatures from them and apply them to our articles. Both sets must be scored
identically, so this step runs steps 2-5 on the Cook articles with our results wherever the
scale is set: step 2's cleaning lists plus two lists for the Cook outlets
(`resources/cleaning/media_names_cook.txt`, `byline_patterns_cook.tsv`, used here only), step
3's CKIP model and cache, **our vocabulary** from step 4 (words only the Cook articles use,
often mainland usage such as 特朗普, 芯片, 報道, are left out), and step 5's word scores and
**corpus mean μ**. The fetched text comes from `data/cook/framing_articles.sqlite` (never
committed; `tools/fetch_framing_dataset.py` fetches or retries links). A link whose text repeats
an earlier link's is removed. Needs the GPU for CKIP (about a minute).

| File | Contents |
|---|---|
| `bias.npy`, `intensity.npy` | Article × axis scores; rows follow `docs.csv`, columns `axes.csv`. Input for step 8 |
| `docs.csv` | Per article: link, outlet, split, year, converted from Simplified, frames, vocabulary words, all words |
| `labels.csv` | The 14 frames as 0/1 columns, rows as `docs.csv` |
| `skipped_articles.csv` | Every dataset link not scored, and why (not fetched, page too short, duplicate, too few words) |
| `articles.jsonl.gz` | Cleaned title and text and the words |
| `cleaning_report.csv`, `byline_matches.csv`, `template_passages.csv`, `examples.csv` | As in step 2, for the Cook outlets. **Review** `byline_matches.csv` after editing the lists |
| `coverage.csv` | Per outlet (Cook and ours): share of all words and of content words in the vocabulary |
| `missing_words.csv` | The Cook content words most often left out, with how many of our articles use them |
| `axis_shift.csv` | Per axis: Cook mean minus our mean, in our standard deviations, and the ratio of spreads. A shift across all axes in one direction would point to a scale problem |
| `info.json` | What produced the scores, articles per frame |

### Step 7: topics

Gives every article, ours and the Cook et al. ones, one topic from one shared list
([`resources/topics/topics.tsv`](resources/topics/topics.tsv)): 20 **atomic** topics (one plain
subject each), each in one of 12 **groups** for analysis (the file's third column). Topics are
by subject, not place; the descriptions, which the model reads, carry the tie-break rules
(politics / defence_military / cross_strait / international). A local language model in LM
Studio reads the title and the first 800 characters of the cleaned text and answers with one
topic, thinking off, temperature 0.

- **Before running:** load the model in LM Studio with its *default* load settings set (context
  about 8,192, concurrent predictions 3), so a reload after a crash keeps them; start the local
  server; close GPU-hungry programs (a browser can push a 10 GB card over the edge).
- `python run.py topics --limit 5` tries 5 articles first.
- Answers are cached per article and prompt: a rerun only asks for new or changed articles.
  Changing a description relabels everything (about 30 minutes for 3,818 articles); changing a
  group or `topics.merge` relabels nothing.
- Requests run in parallel (`topics.concurrency`, 6 is a good value with 3 slots in LM Studio).
  If LM Studio's engine crashes, all requests pause and one checks every 10 s until the model
  answers again; nothing is lost.
- A made-up topic ("education_lifestyle") is asked again with the list of allowed codes; an
  abbreviation that clearly means one topic ("education") is accepted.

| File | Contents |
|---|---|
| `topics.csv` | Per article: set (ours, cook), link, outlet, section, `topic`, `group`, the model's own answer, scored. Input for steps 8–10 |
| `summary.csv`, `summary_groups.csv` | Articles per topic / group and set |
| `frames_by_topic.csv`, `frames_by_group.csv` | Cook articles: frame × topic / group counts |
| `section_agreement.csv` | Ours: outlet section × group; agreement is scored on subject sections only (健康, 體育, 財經 ...), place sections (國際, 大陸, 兩岸) are shown |
| `check_sample.csv` | The hand check (10 per topic and set). **Kept with your marks** when the step runs again: marks stay where the group is unchanged, are cleared and flagged (`label_changed`) where it changed; new topics are topped up. The previous file is saved as `check_sample_previous.csv` |
| `failures.csv` | Articles the model could not label (run again to retry) |
| `cache/`, `info.json` | Stored answers; model, list checksum, agreement, confusion between politics and cross_strait |

## Settings (`config.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `fetcher.dir` | `../NewsBiasDetection` | The fetcher's folder; its code decides which articles are usable |
| `fetcher.database` | `../NewsBiasDetection/news.sqlite` | Its database, opened read-only |
| `output_dir` | `output` | Where results go. Use another folder (e.g. `output_politics`) to keep an experiment separate |
| `axes.file` | `resources/axes/axes_zh.csv` | The axis set; see [`resources/axes/README.md`](resources/axes/README.md) |
| `load.months` | `null` (all) | `"2026-01"` or `"2026-01..2026-03"` |
| `cleaning.media_names_file`, `byline_patterns_file`, `notice_types_file` | files in `resources/cleaning/` | The lists used by step 2; each file explains its format at the top |
| `cleaning.template_min_chinese_chars` | `12` | Fewest Chinese characters in a passage counted as repeated template text |
| `cleaning.template_min_articles` | `5` | In how many articles of one outlet a passage must appear |
| `cleaning.examples_per_outlet` | `5` | Articles per outlet in `examples.csv` |
| `segmentation.model` | `bert-base` | CKIP model: `bert-base` (most accurate), `albert-base`, `albert-tiny` (fastest) |
| `segmentation.device` | `0` | GPU index; `-1` runs on the CPU (much slower) |
| `segmentation.batch_size` | `32` | Lower it if the GPU runs out of memory |
| `segmentation.include_title` | `true` | Segment the title together with the text |
| `segmentation.chunk_size` | `500` | Articles per saved batch |
| `segmentation.backend` | `ckip` | `whitespace` is only for the tests |
| `vocabulary.stopword_files` | the two files in `resources/stopwords/` | Words never counted |
| `vocabulary.keep_words_file` | `resources/stopwords/keep_words.txt` | Words exempt from the digit and Latin-only rules |
| `vocabulary.drop_digit_words` | `true` | Drop words containing a digit |
| `vocabulary.drop_latin_only` | `true` | Drop words without a Chinese character |
| `vocabulary.min_articles` | `3` | A word must appear in at least this many articles |
| `vocabulary.max_article_share` | `0.5` | ... and in at most this share of all articles |
| `vocabulary.min_words_per_article` | `30` | Articles with fewer vocabulary words are left out |
| `embedding.model` | `Qwen/Qwen3-Embedding-4B` | Embedding model; a new model gets its own cache |
| `embedding.dtype` | `bfloat16` | `bfloat16`, `float16` or `float32` |
| `embedding.quantization` | `none` | `8bit` if the GPU runs out of memory (needs `bitsandbytes`) |
| `embedding.batch_size` | `128` | Lower it if the GPU runs out of memory |
| `embedding.backend` | `sentence_transformers` | `fake` is only for the tests |
| `cook.dataset_file` | `resources/framing/chinese_news_framing_dataset.csv` | Links and frame labels |
| `cook.database` | `data/cook/framing_articles.sqlite` | The fetched Cook articles |
| `cook.outlets_file` | `resources/framing/outlets.tsv` | Link host → outlet name |
| `cook.media_names_file`, `byline_patterns_file` | files in `resources/cleaning/` | Extra lists for the Cook outlets only |
| `cook.examples_per_outlet` | `3` | Articles per outlet in `examples.csv` |
| `topics.file` | `resources/topics/topics.tsv` | The topic list: id, description (the prompt), group |
| `topics.section_map_file` | `resources/topics/section_map.tsv` | Sections naming a group, for the check |
| `topics.model` | `qwen/qwen3.5-9b` | As LM Studio lists it |
| `topics.base_url` | `http://localhost:1234/v1` | LM Studio's server |
| `topics.api` | `native` | `native` (thinking off in every request; LM Studio 0.4+) or `openai` |
| `topics.concurrency` | `6` | Requests open at once (LM Studio runs its slots, the rest wait inside it) |
| `topics.context_length` | `null` | `null` = as loaded in LM Studio |
| `topics.chars` | `800` | Characters of text shown after the title |
| `topics.max_tokens`, `timeout`, `think` | `100`, `120`, `false` | Answer length, seconds per answer, thinking |
| `topics.merge` | `{}` | Topics folded into others afterwards, no relabelling |
| `topics.check_per_topic` | `10` | Hand-check articles per topic and set |

## Project layout

```
config.yaml        settings (paths relative to this folder)
run.py             python run.py <step>
newsbias/          the code: common.py, axes.py, and one module per step (load.py, clean.py, ...)
resources/         lists you edit by hand: axes/ (axis files), cleaning/ (names, bylines, notices),
                   stopwords/ (stopwords, keep-list) and framing/ (the Cook et al. dataset)
tools/             fetch_framing_dataset.py: fetches the Cook et al. articles
data/              the fetched Cook et al. articles (not in git: copyrighted text)
docs/plans/        the plan behind each step; docs/notes/ pilots and other records
tests/             fake data and tests (local only, not in git): python -m pytest tests
output/            results, one folder per step (not in git: contains article text)
```

## Tests

```
python -m pytest tests
```

The tests build a small fake database (`tests/make_fake_db.py`) that exercises every selection
rule, made-up articles for each cleaning rule, small articles for segmentation and embedding
(a whitespace splitter stands in for CKIP and fixed random vectors for Qwen3, so no GPU is
needed), and check every axis file in `resources/axes/`. They need the fetcher folder next to this one.

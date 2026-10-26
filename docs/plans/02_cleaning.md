# Plan 2: cleaning the article text

Status: done (approved and built 2026-10-26). This file is the record of the plan; the
roadmap doc "NewsBiasDetectionProgram Roadmap" only holds the plan being worked on.

Step 2 removes text that comes from the outlet's page rather than its reporting (bylines,
credits, repeated footers and notices), and replaces media names with a placeholder, so that
later steps measure only how the news is written. It works on the plain text, before word
segmentation (CKIP is step 3).

## Why clean at all

Outlets attach standard text to many articles: crisis-hotline and anti-violence notices,
investment-risk disclaimers, app promotions, donation appeals, and their own names. These
contain exactly the words the axes measure (暴力, 風險, 傷害, 自由 ...). Left in, an outlet
would look "framed" by its own page template.

## A. What happens to each article, in order (as built)

1. **Normalize.** Unicode NFKC (full-width letters and brackets become half-width), URLs
   removed, spaces collapsed, line breaks kept.
2. **Remove bylines, datelines, credits and page notices.** Every match of a pattern in
   `resources/cleaning/byline_patterns.tsv` is deleted: CNA datelines and editor lines,
   reporter lines, photo and image credits, LTN's footer, reprint notices, outlet reminders,
   hotline lines and UDN's audio-player label. This text differs in every article, so rule 3
   can't catch it.
3. **Remove repeated templates.** A passage with at least 12 Chinese characters that appears
   in at least 5 articles of the **same outlet** is deleted. Latin letters, digits and
   punctuation don't count toward the length. Both numbers are settings
   (`cleaning.template_min_chinese_chars`, `cleaning.template_min_articles`). Passages shared
   across outlets (quotes, statements) are kept. Each removed passage is labelled with
   `resources/cleaning/notice_types.tsv` for the reports.
4. **Replace media names** in `resources/cleaning/media_names.txt` with the placeholder word
   `outletname` (a space on each side), in the title and the text. Step 3 drops it after CKIP
   (and strips symbols CKIP glues to it), so names never reach the analysis.

Titles get steps 1 and 4 only. Deleted text is replaced by a space.

## B. Differences from the old program

| | Old program | Plan 2 |
|---|---|---|
| Where cleaning happens | Partly before CKIP (names, byline markers), partly after (templates) | All on the text, before CKIP |
| Bylines | Wrapped in marker words, removed after CKIP; CKIP sometimes broke the markers | Deleted directly; no markers needed with one cleaning mode |
| Template unit | 6 consecutive words, after CKIP | 12 Chinese characters, before CKIP |
| Result you can read | Only word lists | `articles.jsonl.gz` with the cleaned text, plus before/after examples |
| Effect on word splitting | Names replaced and text normalized before CKIP; markers sometimes glued to neighbours | Same name replacement and normalization; only characters next to a removed passage see different context; removed text becomes a space |
| CKIP speed | Segmented the full text | Slightly faster, by the share removed |
| Changing a cleaning setting | Template thresholds without rerunning CKIP | Any change means running CKIP again (about 5–10 min for 3,544 articles on the RTX 3080); step 3 will detect it |

## C. Files

- `resources/` (new): one folder for every list edited by hand. `resources/cleaning/` holds
  `media_names.txt`, `byline_patterns.tsv`, `notice_types.tsv` (entries copied from the old
  program's `stopwords/`; header comments updated; five patterns added, see below).
  `axes/` moved to `resources/axes/` (`axes.file` updated).
- `newsbias/clean.py`: the step. `config.yaml` gets a `cleaning:` section.
- `README.md` and `docs/plans/01_skeleton_and_load.md` updated.

## D. Step 2: `python run.py clean`

Reads `output/01_load/articles.jsonl.gz`; writes `output/02_clean/`:

| File | Contents |
|---|---|
| `articles.jsonl.gz` | Step 1's fields with the cleaned title and text (`n_chars` cleaned, `n_chars_raw` before). Input for step 3 |
| `summary.csv` | Per outlet: characters before and after (placeholders not counted), share removed as bylines and as templates, names replaced |
| `byline_matches.csv` | Per pattern and outlet: matches and five examples |
| `template_passages.csv` | Per outlet: each removed passage, in how many articles, notice types |
| `template_usage.csv` | Per outlet: how many articles carry each notice type |
| `examples.csv` | 5 random articles per outlet, before and after |

## E. Decisions (confirmed 2026-10-26)

- All cleaning on the text before CKIP; bylines deleted directly (no marker words)
- Template rule: started as 15 characters in 5 articles; changed while building (below)
- Lists in `resources/cleaning/`; `axes/` moved to `resources/axes/`
- Placeholder word `outletname` for media names, dropped after CKIP

## Changes found while building (all approved 2026-10-26)

1. **Template rule counts only Chinese characters, threshold 12.** With 15 characters of any
   kind, name glosses such as `美國總統川普(Donald Trump)` were removed in all 8 outlets
   (they repeat because an outlet covers a story often). Tested on the real articles:

   | Rule (5+ articles, same outlet) | Passages removed | Matching no notice type | Reporting removed |
   |---|---|---|---|
   | 15 characters of any kind (planned) | 224 | 179 | name glosses in all 8 outlets |
   | 10 Chinese characters | 75 | 10 | e.g. 地檢署襄閱主任檢察官 |
   | 12 Chinese characters (chosen) | 60 | 0 | none found |
   | 15 Chinese characters | 49 | 0 | none, but misses 11 real notices |

2. **Two patterns for page text the template rule can't catch:** `reprint_notice` (a line of
   at most 120 characters with 授權/版權 and reprinting: 轉載, 刊出, 刊載, 刊登, 原文見, 授權自;
   65 matches, all notices) and `audio_player` (UDN's 聽新聞 0:00 / 0:00, 16 matches).
3. **Three fixes for leftovers found after 1–2:** `cna_dateline` widened to datelines ending
   in 報導 (84 more); `outlet_reminder` (三立新聞網提醒您:, 《中天關心您|…》; 141, all notices);
   `hotline_notice` (a line of at most 60 characters with a hotline and a number and no
   reporting verb 表示/呼籲/指出/強調; 141, one SETN lottery line not a notice).

## Outcome (2026-10-26)

- Tests: 35 passed (the 3 step 1 tests and every cleaning rule on made-up articles: template
  in 5 articles removed, in 4 kept, across outlets kept, name gloss kept, Chinese characters
  only counted; each byline and notice pattern removes its example; reporting that mentions
  授權 or a hotline is kept; names replaced but not inside 如日中天, 三立方公尺, concepts).
- Real articles (3,544, January 2026): text removed per outlet 0.0–4.2% of characters
  (bylines + templates: ETtoday 4.2%, LTN 4.2%, CNA 4.0%, SETN 2.2%, PTS 0.0%), mostly bylines
  and credits, plus LTN's app promotion (templates 1.8%). In the final run the new patterns
  matched 445 CNA datelines, 141 outlet reminders and 137 hotline lines (4 fewer than tested
  alone, because those lines were already taken by the reminder pattern). Template passages left for the rule: 28, all labelled with a notice type.
- Against the old program: byline matches identical before the new patterns were added
  (same counts per pattern and outlet); 46 of its 47 template passages gone from the new
  text (the 47th is in one TVBS article, as in the old program).
- Left in the text, each fewer than 5 times per outlet: ETtoday's opinion disclaimer (4),
  hotline sentences inside ETtoday reporting (4), 3 reminder lines. Candidates for the lists
  later.
- Small additions beyond the plan: `n_chars_raw` in the output; placeholders not counted in
  `summary.csv`'s characters after cleaning.

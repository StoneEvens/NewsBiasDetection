# Plan 7: topic grouping for both article sets

Status: done (approved 2026-10-27, amended 2026-10-29, built and run 2026-10-27 to 2026-10-29;
labelling run by Steven with LM Studio, hand checks by Steven). This file is the record of the
plan; the roadmap doc "NewsBiasDetectionProgram Roadmap" only holds the plan being worked on.

Step 7 gives every article, ours and the Cook et al. ones, **one topic from one shared list**.
Frames go with topics (crime stories carry the Crime frame), so without topics a frame
signature can learn "this is a crime story" instead of "this is crime framing". How step 8
uses topics is decided in Plan 8.

## A. One shared list, by subject

The old program had two schemes (section-based categories for our articles, a hand-written
list for the Cook articles). Step 8 learns from the Cook articles and step 9 applies the result
to ours, so both sets get **the same list, assigned the same way**. Topics are by **subject,
not place**: an article on the US election is politics, whoever wrote it.

The first list had 12 topics. After two runs and a hand check it was replaced by **20 atomic
topics in 12 groups** (amendment, section F); the groups are the 12 original topics.

| Topic | Group | Topic | Group |
|---|---|---|---|
| politics | politics | science_technology | science_environment |
| defence_military | politics | environment_energy | science_environment |
| cross_strait | cross_strait | weather | science_environment |
| international | international | culture_arts | culture_religion_education |
| economy | economy | religion | culture_religion_education |
| transport_infrastructure | economy | education | culture_religion_education |
| crime_justice | society_law | disasters_accidents | disasters_accidents |
| society | society_law | sports | sports |
| health | health | entertainment | entertainment_lifestyle |
| | | lifestyle | entertainment_lifestyle |
| | | other | other |

The Chinese description of each topic (what the model reads) is in
`resources/topics/topics.tsv`. Tie-break rules in the descriptions:

- **politics:** politics inside one country or region, including China's and Hong Kong's
  internal affairs; even if China is mentioned (party fights over the defence bill). Defence and
  transport have their own topics.
- **defence_military:** Taiwan's armed forces, defence policy, procurement and budget, drills and
  equipment. PLA pressure on Taiwan is cross_strait; other countries' militaries and wars are
  international.
- **cross_strait:** relations between China and Taiwan are the main subject (PLA activity and
  Taiwan Strait security, exchanges, Beijing's statements or policy on Taiwan, Taiwan's China
  policy). China's relations with other countries are not.
- **international:** relations between countries, including China with other countries and the
  US with Taiwan (arms sales).
- Weather that causes damage is disasters_accidents; tech companies' business news is economy;
  traffic accidents are disasters_accidents.

politics, cross_strait and international stay separate (decided 2026-10-27): cross-strait news
is a large share of ours and likely where outlets frame most differently, and filing it under
politics or international would itself take a position. Merging later is free
(`topics.merge`), splitting would need relabelling.

## B. How articles get a topic

A local language model (Qwen 3.5 9B, Q4, in LM Studio on Steven's RTX 3080) reads the title and
the first 800 characters of the cleaned text (steps 2 and 6) and answers with one topic,
temperature 0, thinking off. Answers are cached per article under a fingerprint of the model
and the prompt. Alternatives considered: embedding similarity to the descriptions (agreed with
the language model on 67% of the Cook articles in the old program) and seed sections (the Cook
articles have no sections).

## C. Checks

- **Against our outlets' sections**, by group. Only **subject** sections count (健康, 體育,
  財經/產經/股市/證券, 娛樂/影劇/星聞, 社會, 政治 ...). **Place** sections (國際, 全球, 日韓,
  大陸, 兩岸) hold every subject from a place (a Swiss bar fire is disasters, China's car sales
  are economy), so they are shown but not scored (decided after the first run, where 國際
  agreed 30%, mostly by design). They are used for the politics vs cross_strait confusion check.
- **Hand check**: 10 articles per topic and set in `check_sample.csv`, marked by Steven.
- **Frames by topic and group** for the Cook articles.

## D. Files

- `newsbias/topics.py`; `resources/topics/topics.tsv` (id, description, group) and
  `section_map.tsv` (section, expected group, subject or place).
- `config.yaml`: section `topics:`. `requirements.txt`: `requests`. `run.py`: `--limit N`.

## E. Decisions (confirmed 2026-10-27 and 2026-10-29)

- One shared topic list for both sets, by subject not place
- Topics from the local language model, checked against outlet sections and by hand
- One topic per article (second topic, short label and confidence dropped on 2026-10-29)
- Model: Qwen 3.5 9B in LM Studio, the same as the old program
- Tie-break rule for politics / cross_strait / international (2026-10-27)
- 20 atomic topics in 12 groups, with the descriptions in topics.tsv (2026-10-29)
- How step 8 uses topics or groups is decided in Plan 8

## F. Changes found while building

1. **First run: slow and failing** (2026-10-27). In 1 h 40 min only 3 answers were saved: Qwen
   3.5 thinks before answering and used its whole token budget. LM Studio's engine also crashed
   now and then ("Engine protocol predict request failed: fetch failed"), and reloaded the model
   with its default settings, thinking on again. Fixes: LM Studio's **native API**
   (`/api/v1/chat`) with `reasoning: "off"` in every request, so thinking stays off after any
   reload (presets can't be chosen through the API); failures logged at once with their reason;
   `--limit` for a quick trial; waits of 10 and 30 s before retries.
2. **Made-up topics.** Without a JSON schema (the native API has none) the model sometimes
   shortened a topic ("education") or blended two ("education_lifestyle"). An abbreviation that
   clearly means one topic is accepted; otherwise the article is asked again with the list of
   allowed codes.
3. **Section check on subject sections only** (see C).
4. **Speed** (2026-10-29). The first full run took over 3 hours (about 3 s per article). The
   model now answers with the topic only, and requests run in parallel: LM Studio runs 3, more
   wait inside it so the GPU never waits for the next request (`topics.concurrency`, 6 to 9 used).
   A full run now takes about 30 minutes. LM Studio's own speed numbers and the average number
   of open requests are logged.
5. **Engine crashes** (2026-10-29). When LM Studio's engine stops, every open request fails at
   once, then "Model does not exist" while it reloads. Now all requests pause and one checks
   every 10 s until the model answers; nothing is lost or counted as failed (gives up after 10
   minutes). The crashes were memory: they stopped after the browser was closed.
6. **Hand check carried over.** A rerun keeps the same check articles: marks stay where the
   group is unchanged, a label that now equals the given better_topic becomes correct, other
   changed rows are cleared and flagged; topics with fewer than 10 checked articles are topped
   up.
7. **Atomic topics** (amendment, 2026-10-29). The second run's hand check found 194 of 211
   correct (92%; about 96–97% weighted by topic size). The errors clustered in compound or
   missing topics: China's relations with other countries labelled cross_strait (Cook 4/10 right),
   weather and horoscopes in other, snow reports in disasters; and both made-up answers
   ("education_lifestyle", "infrastructure_transportation" for an MRT article) came from
   missing topics. Transport and public works (64 articles) and Taiwan's defence (F-16,
   submarine, ammunition) had no home. The list became 20 atomic topics in 12 groups (A).

## Outcome (2026-10-29)

- Tests: 82 passed (fake model): list and tie-break rules in the prompt; abbreviations and
  made-up topics; cache reuse, merge without new answers; failures listed; parallel requests
  give the same labels and a slow article holds up no other; a simulated engine crash pauses
  everyone and loses nothing; native API sends thinking off and reads the answer; hand-check
  marks carried over by group, from the old 12-topic file too.
- **All 3,818 articles labelled** (3,544 ours, 274 Cook), none failed; final run about 30 min.

| Topic | Ours | Cook | Topic | Ours | Cook |
|---|---|---|---|---|---|
| politics | 328 | 35 | science_technology | 65 | 3 |
| defence_military | 120 | 6 | environment_energy | 49 | 4 |
| cross_strait | 64 | 4 | weather | 87 | 3 |
| international | 270 | 62 | culture_arts | 48 | 13 |
| economy | 611 | 51 | religion | 9 | 14 |
| transport_infrastructure | 112 | 2 | education | 39 | 6 |
| crime_justice | 342 | 13 | disasters_accidents | 262 | 23 |
| society | 306 | 19 | sports | 190 | 1 |
| health | 189 | 14 | entertainment | 288 | 0 |
| | | | lifestyle | 160 | 1 |
| | | | other | 5 | 0 |

  By group (Cook): international 62, economy 53, politics 41, culture_religion_education 33,
  society_law 32, disasters 23, health 14, science_environment 10, cross_strait 4, sports 1,
  entertainment_lifestyle 1.
- **Hand check (final): 314 of 324 correct (97%).** Weighted by how many articles each topic
  has: **ours 98.8%, Cook 95.3%**. The 10 errors are scattered (two Cook cross_strait articles
  about China and Hong Kong or a Chinese drone, a zoo story as culture_arts, a church raid as
  religion instead of crime, an illegal-hotel fine as transport, a Kim Jong Un story as
  religion, a self-help piece as society).
- **Section agreement** (subject sections, by group): 76.3% of 1,837 articles (first run
  75.6%): sports 98%, health 92%, economy 88%, entertainment_lifestyle 82%, science_environment
  71% (46% before weather had a topic), politics 65% (52%; defence now counts), society_law 60%
  (most misses are accidents filed under 社會, which the list sends to disasters). The section
  check measures how often outlets file by the same rules, not label errors: the hand check
  found 97% correct.
- **politics vs cross_strait:** 5.6% of politics-section articles labelled cross_strait, 11.8%
  of cross-strait-section articles labelled politics (China's and Hong Kong's internal affairs
  now go to politics, by the rule). Both well under the one-third threshold: no merge.
- **Scaling** (noted 2026-10-29): a run labels about 2 articles per second, and only new
  articles need labels. A pilot of a fast classifier trained on these labels (word counts from
  step 3, logistic regression, cross-validated) agreed with the model on 80% overall and 95% on
  the half it was most sure of: an option if the corpus grows a lot (classifier for the sure
  articles, language model for the rest).
- **To watch:** a few articles about PLA pressure went to defence_military although the rule
  says cross_strait ("一週大事…中共擴大環台軍演", "美智庫分析武力犯台代價"); the hand check found
  no errors there (defence 16/16), so the rule stays as is.

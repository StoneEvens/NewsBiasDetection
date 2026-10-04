# News Bias Detection

A research project on how Taiwanese news outlets convey stance through word choice and framing.
This repository holds the data-collection stage.

**Collected data is not part of this repository.** The SQLite database and exports contain full
article text and stay on the machine that runs the collector (see `.gitignore`).

## Pilot collector

Collects a **stratified random sample** of one week of news from eight Taiwanese outlets, in
Chinese only. It defaults to 15 articles per outlet per day, about 840 articles in all. It then
produces a quality report so you can check whether date, section and body text come out cleanly
before scaling up.

| key | outlet | working label | how the week is found |
|---|---|---|---|
| `ltn` | 自由時報 | green | sequential article IDs, several URL patterns tried per ID |
| `setn` | 三立新聞網 | green | sequential article IDs |
| `udn` | 聯合報 | blue | sequential article IDs |
| `ctinews` | 中天新聞網 | blue | monthly sitemaps listing every article (archive starts Jan 2026) |
| `cna` | 中央社 | baseline | date + daily sequence number |
| `pts` | 公視新聞網 | baseline | sequential article IDs |
| `ettoday` | ETtoday新聞雲 | commercial | sequential article IDs |
| `tvbs` | TVBS新聞網 | commercial | sequential article IDs |

Camp labels are working assumptions for stratification, not research findings.

## Setup (Windows)

You need Python 3.9 or later.

```powershell
cd path\to\news-bias-detection
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q        # offline self-test, should print "19 passed"
```

## Setup (Linux server)

```bash
git clone <your repository URL> news-bias-detection
cd news-bias-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

Long runs should survive a dropped SSH connection. Start them inside `tmux` (or with `nohup ...
> collect.log 2>&1 &`). Re-running after an interruption resumes from the cache.

## Run

**1. Smoke test first.** This takes about 3 minutes and fetches 2 articles per day from two outlets:

```powershell
python collect.py --contact you@example.com --outlets pts,cna --per-day 2
python report.py
```

**2. Full pilot.** This covers the last 7 full days and all outlets in parallel, and takes about 15–25 minutes:

```powershell
python collect.py --contact you@example.com
python report.py
```

`--contact` is put in the User-Agent so a site operator can reach you if they have a concern.
Use a real address.

Useful options:
- `--start 2026-09-24 --end 2026-09-30`: choose the window.
- `--per-day 30`: take a bigger sample.
- `--seed 42`: make the sample reproducible.
- `--outlets ltn,udn`: run only some outlets.

**Re-running is cheap.** Every page fetched is cached in `pilot.sqlite`, and known-missing URLs
are never requested twice. If a run is interrupted, just run it again.

## Outputs

| file | contents |
|---|---|
| `pilot.sqlite` | Everything: articles (including gzipped raw HTML for re-extraction), the sample membership per run, and a log of every request |
| `pilot_report.md` | Coverage per outlet and day, extraction-quality flags, fetch errors, example titles |
| `pilot_sample.csv` | One row per sampled article, metadata only. Opens in Excel |
| `pilot_sample.jsonl` | The same rows plus full body text, for analysis |

## How it works

For each outlet the sampler works out which article URLs belong to the week:

- **Sequential IDs** (SETN, UDN, PTS, ETtoday, TVBS):
  1. Read the newest ID from the outlet's sitemap.
  2. Binary-search the ID space, fetching about 15–30 articles, to find the IDs for the window's first and last day.
  3. Try random IDs in that range.

  These sites ignore the section or date part of the URL, so an ID alone is enough.
- **Date + sequence** (CNA): try random sequence numbers for each day.
- **Monthly sitemaps** (CTi News): read the complete article list for each month in the window,
  group it by date and sample from it. This is the cheapest method: almost every request is a
  kept article. Articles edited after the window ends are tried last, because an edit moves
  the sitemap date forward.
- **Sequential IDs with several URL patterns** (Liberty Times): its news, finance, sports,
  entertainment, health, military and arts sites share one ID counter. The politics URL
  redirects to the right site for most stories; society and life stories don't redirect, so
  those two URLs are tried next. City-level local news (`/news/Taipei/…`, about 20 city paths)
  is left out to keep the number of requests reasonable. The section label comes from the final
  URL (e.g. `ent.ltn.com.tw` → 娛樂), because redirected pages often declare a wrong one.

  An earlier version used Liberty Times' section list API. That API only goes back about 500
  items per section, roughly 3 days for politics, so the older days of the week were filled
  mostly with international news. The ID method avoids that bias.

Every candidate is fetched, and its *real* publish time is read from the page. The publish time
is taken from JSON-LD, then meta tags, then a `<time>` tag, then the visible text. A candidate
counts toward a day's quota only if it meets all of these:

- it was really published that day;
- it has a title and a body of at least 50 characters;
- it is Chinese: the declared page language, when present, must be `zh-*`, and at least half of
  the body's *letters* must be Chinese characters (digits and punctuation are ignored, so stock
  tables and score-heavy sports stories still count). PTS also runs Indonesian, Thai, Vietnamese,
  English and Taigi news on the same article-ID sequence, and Liberty Times reposts English
  Taipei Times stories. Those pages are stored but never sampled, and the report counts them as
  "non-Chinese skipped".
- it is not an error page served with status 200 ("soft 404"), recognised by its title or by a
  short body such as "頁面被移除或者是不存在".

This keeps the sample uniform across days even though the discovery methods differ.

## Disabled outlet: China Times

China Times (`chinatimes`) is still defined but no longer runs by default; CTi News (same owner,
Want Want) replaces it. It is the slowest outlet. Only about 7% of its daily sequence numbers are real-time
news pages, and its sitemaps stop in June 2025, so it gets a larger attempt budget
(`attempt_factor=25` in `outlets.py`). A full week at 15 per day takes about an hour. Library
news databases such as 台灣新聞智慧網 prohibit crawling. Run it explicitly with
`--outlets chinatimes` if needed.

## Politeness and limits

- **Rate limits:**
  - At most one request every 2–2.5 s per host (`--delay`).
  - Exponential back-off on 429 and 5xx responses, honouring `Retry-After`.
- **robots.txt** is checked before every URL.
- **Usage restrictions:**
  - **UDN**'s robots.txt says its content may not be used for machine learning or AI. The
    pilot's word-level analysis is a grey area: email copyright@udn.com before you scale up,
    or use 聯合知識庫 through your library.
  - Several outlets (CNA, Liberty Times, China Times) opt out of AI *training*. Don't fine-tune
    models on this text without permission.
- **Keep the text private.** For anything you share or publish, release URLs plus derived
  features (counts, annotations), not article text.
- Paywalled or member-only articles are not handled. They show up as short bodies in the
  report.

## What to look at in the report

1. **Coverage table:** every outlet should reach the target on every day. If an outlet falls
   short, check its hit rate and fetch problems. You may need to raise `--attempt-factor` or
   adjust that outlet's `seq_ranges` / `ids_per_day_guess` in `twnews/outlets.py`.
2. **"date found via":** `jsonld` or `meta:` is reliable. A lot of `text_regex` or
   `trafilatura(date only)` means dates are guessed, so spot-check them.
3. **"short" and "low CJK":** these suggest boilerplate, video-only pages or extraction
   failures. Open a few `final_url`s and compare them with the stored text.
4. **No section:** section labels feed the stratification. If one outlet is mostly missing
   them, we can add a site-specific rule.
5. **Non-news items** (lottery numbers, horoscopes, quizzes) are not filtered yet. Note what you
   see so we can exclude them by URL pattern or section.

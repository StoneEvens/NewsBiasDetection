# News Bias Detection

A research project on how Taiwanese news outlets convey stance through word choice and framing.
This folder holds the news collector, a tool outside the pipeline: it builds the database that step S1 reads. Run every command from the repository root; everything it writes goes under `data/news_collection/` (gitignored): the database (`data/news_collection/news.sqlite`, or `data/news_collection/pilot.sqlite` in pilot mode), raw HTML (`data/news_collection/html/`) and the report's exports (`data/news_collection/exports/`).

**Collected data is not part of this repository.** The SQLite database, raw-HTML files and
exports contain full article text and stay on the machine that runs the collector (see
`.gitignore`).

## What it collects

A **stratified random sample** of Chinese-language news from eight Taiwanese outlets. It works
in two modes:

- **Pilot mode** checks the pipeline on a few days, with a fixed number of articles per outlet
  per day (default 15).
- **Dataset mode** builds the real corpus one calendar month at a time, with a fixed number of
  articles per outlet per week (default 100). For example, January–September 2026 gives about
  3,900 articles per outlet.

| key | outlet | working label | how a period's articles are found |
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
cd path\to\NewsBiasDetection
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tools/news_collection/tests -q        # offline self-test, should print "41 passed"
```

## Setup (Linux server)

```bash
git clone <your repository URL> NewsBiasDetection
cd NewsBiasDetection
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt    # --no-cache-dir saves ~100 MB of disk
python -m pytest tools/news_collection/tests -q
```

## Pilot mode

**1. Smoke test first.** This takes about 3 minutes and fetches 2 articles per day from two outlets:

```powershell
python tools/news_collection/collect.py --contact you@example.com --outlets pts,cna --per-day 2
python tools/news_collection/report.py
```

**2. Full pilot.** This covers the last 7 full days and all outlets in parallel, and takes about
15–25 minutes:

```powershell
python tools/news_collection/collect.py --contact you@example.com
python tools/news_collection/report.py
```

`--contact` is put in the User-Agent so a site operator can reach you if they have a concern.
Use a real address.

Useful options:
- `--start 2026-09-24 --end 2026-09-30`: choose the window.
- `--per-day 30`: take a bigger sample.
- `--seed 42`: make the sample reproducible.
- `--outlets ltn,udn`: run only some outlets.

## Dataset mode (one month at a time)

```bash
python tools/news_collection/collect.py --contact you@example.com --db data/news_collection/news.sqlite --month 2026-01..2026-09
python tools/news_collection/report.py --db data/news_collection/news.sqlite --month 2026-01..2026-09
```

- **Months are collected one after another.** Each month takes roughly 1.5–2 hours. Liberty
  Times and UDN are the slowest outlets and set the pace.
- **Sampling is per week.** `--per-week 100` is the default. Weeks run Monday–Sunday. A week cut
  off by the month's edge gets a proportional share: for example, a 4-day stub gets 57.
- **Resuming and topping up are automatic.** Running the same command again re-checks each
  outlet's earlier sample for that month against the current rules. An outlet whose sample is
  still complete is skipped. Otherwise its valid articles are kept and only the missing ones
  are collected. That covers interrupted runs, outlets that failed, and articles a later rule
  change excludes (e.g. the Taigi fix). Use `--redo` to sample a month from scratch.
- **The current month** is collected up to yesterday and is not marked complete. Run it again
  after the month ends.
- **Raw HTML goes to one file per month**, e.g. `data/news_collection/html/2026-03_20261005-013000.sqlite`, not into
  the main database. That keeps `news.sqlite` small (about 25 MB per month) and lets each
  month's HTML (about 200–300 MB) be moved off a small server. Use `--html none` to keep no raw
  HTML at all, or `--html db` for the pilot behaviour.
- **The report** combines the months into `data/news_collection/exports/dataset_report.md`, `dataset_sample.csv` and
  `dataset_sample.jsonl`. Its **coverage check** lists any week of any outlet that fell short
  of its target.

## Running on a small VPS, with off-site storage

With `--upload REMOTE:PATH`, after each month the collector:

1. **moves** that month's raw-HTML file to `REMOTE:PATH/html/`, freeing the local disk;
2. **copies** `news.sqlite` to `REMOTE:PATH/` as a backup.

It uses [rclone](https://rclone.org), which supports Google Drive, Google Cloud Storage,
OneDrive, Dropbox, S3 and others. If an upload fails, the local files are kept and are retried
after the next month. Before starting, the collector checks that the remote is writable, so a
wrong setup fails in the first second, not after two hours.

**Disk space needed:** about 650 MB at the end of a 9-month run.

| item | size |
|---|---|
| virtual environment | ~120 MB |
| rclone | ~60 MB |
| `data/news_collection/news.sqlite` | ~25 MB per month, ~225 MB for 9 months |
| one month's raw HTML, before it is uploaded | ~250 MB |

If space gets tight, add `--html none`.

### 1. Install rclone without root

```bash
mkdir -p ~/bin && cd ~/bin
curl -LO https://downloads.rclone.org/rclone-current-linux-amd64.zip
python3 -m zipfile -e rclone-current-linux-amd64.zip .     # or: unzip rclone-current-linux-amd64.zip
mv rclone-*-linux-amd64/rclone . && chmod +x rclone && rm -r rclone-*-linux-amd64*
~/bin/rclone version
```

The collector finds `~/bin/rclone` automatically, or you can pass `--rclone /path/to/rclone`.

### 2. Connect Google Drive (once)

The VPS has no browser, so Google sign-in happens on your PC:

1. On your PC, download rclone for Windows from <https://rclone.org/downloads/> and unzip it.
2. On the VPS, run `~/bin/rclone config` and answer:
   - `n` for a new remote, named `gdrive`;
   - storage type `drive` (Google Drive);
   - leave client_id and client_secret empty;
   - scope `drive.file`, so rclone can only see files it created;
   - leave the next questions at their defaults, until it asks whether to use a web browser to
     authenticate. Answer **No**.
3. rclone prints a command like `rclone authorize "drive" "eyJ..."`. On your PC, open PowerShell
   in the folder where you unzipped `rclone.exe` and run it as `.\rclone.exe authorize "drive"
   "eyJ..."`, then sign in to Google in the browser that opens.
4. Copy the token your PC prints back into the VPS prompt, then finish (no shared drive, keep
   the remote).
5. Test it: `~/bin/rclone mkdir gdrive:NewsBiasDetection && ~/bin/rclone lsd gdrive:`

### 3. Run it so it survives logging out

```bash
tmux new -s collect          # if tmux is missing, see the nohup line below
source .venv/bin/activate
python tools/news_collection/collect.py --contact you@example.com --db data/news_collection/news.sqlite \
    --month 2026-01..2026-09 --upload gdrive:NewsBiasDetection
# detach with Ctrl-b then d; reattach later with: tmux attach -t collect
```

Without tmux:

```bash
nohup python tools/news_collection/collect.py --contact you@example.com --db data/news_collection/news.sqlite \
    --month 2026-01..2026-09 --upload gdrive:NewsBiasDetection > collect.log 2>&1 &
tail -f collect.log          # Ctrl-c stops watching, not the collector
```

If the VPS reboots or the process is killed, run the same command again.

### 4. Afterwards

Download `news.sqlite` from Drive into `data/news_collection/` (or with `scp`), then run `python tools/news_collection/report.py --db data/news_collection/news.sqlite
--month 2026-01..2026-09` on your PC. The `data/news_collection/html/*.sqlite` files on Drive are only needed if you
want to re-extract fields from the original pages later. Each one holds a `pages` table with the
URL and gzip-compressed HTML.

## Outputs

| file | contents |
|---|---|
| `data/news_collection/pilot.sqlite` / `data/news_collection/news.sqlite` | Articles (text and metadata), sample membership per run, runs, and a log of every request. Pilot runs also keep gzipped raw HTML here |
| `data/news_collection/html/<month>_<run>.sqlite` | Dataset mode: raw HTML of every page fetched in that run |
| `data/news_collection/exports/pilot_report.md` / `dataset_report.md` | Coverage per day/week/month, coverage check, extraction-quality flags, fetch errors, example titles |
| `*_sample.csv` | One row per sampled article, metadata only. Opens in Excel |
| `*_sample.jsonl` | The same rows plus full body text, for analysis |

## How it works

For each outlet the sampler works out which article URLs belong to the window (a pilot week or a
dataset month):

- **Sequential IDs** (SETN, UDN, PTS, ETtoday, TVBS):
  1. Read the newest ID from the outlet's sitemap.
  2. Binary-search the ID space, fetching about 15–30 articles, to find the IDs for the window's first and last day.
  3. Try random IDs in that range.

  These sites ignore the section or date part of the URL, so an ID alone is enough.

  **Unused blocks of IDs.** Article numbers sometimes skip ahead: SETN skips about a hundred
  around New Year, and TVBS switched to a new numbering starting at 4,000,000 on 30 July 2026.
  When the 25 IDs on either side of a search point are all empty, the search jumps outward
  (±50, ±100, ±200 …, checking up to 10 consecutive IDs at each stop) and narrows down to where
  articles resume. Some numbering is sparse (older TVBS IDs: about 1 in 4 is an article), so a
  stop can miss by bad luck. Before an empty stretch is believed, 8 points spread across it are
  spot-checked, and if any has an article the search narrows again from there. Only verified
  stretches are stored (`id_gaps` table), so later months skip them at no cost, and verified
  stretches of 2,000+ IDs are left out of sampling.

  **Site errors vs missing articles.** A 404/410 (or a 200 page that is really an error page)
  means "no article here". Anything else (403, 429, 5xx, a timeout, a dropped connection) is a
  *site error* and never counts as "empty". After 15 site errors in a row, or when errors stop a
  search from seeing anything, the outlet pauses for 5, then 15, then 30 minutes and resumes
  where it stopped. Only if the site is still failing after that does the outlet give up for
  that month (re-running the command retries it). The report's "site errors" column counts
  them.

  Since late October 2026 **SETN answers HTTP 500, not 404, for article numbers that don't
  exist** (500s alternate with real articles on neighbouring IDs). For SETN a 500 therefore
  counts as "missing" and is not retried (`missing_statuses` in `outlets.py`). After every 15
  such answers in a row the collector re-requests the last page that worked: if that loads, the
  500s were just unused numbers; if it fails too, SETN is really down and it pauses as above.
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
counts toward a day's (pilot) or week's (dataset) quota only if it meets all of these:

- it was really published in that day or week;
- it has a title and a body of at least 50 characters;
- it is Chinese: the declared page language, when present, must be `zh-*`, and at least half of
  the body's *letters* must be Chinese characters (digits and punctuation are ignored, so stock
  tables and score-heavy sports stories still count). PTS also runs Indonesian, Thai, Vietnamese,
  English and Taigi news on the same article-ID sequence, and Liberty Times reposts English
  Taipei Times stories. Those pages are stored but never sampled, and the report counts them as
  "non-Chinese skipped".
- it is Mandarin, not Taiwanese (台語文). PTS also publishes Taigi stories written in Chinese
  characters and declared `zh-hant`, so the character check can't catch them. They are
  recognised by PTS's note 「（新聞標題、導言為台語文）」 / 「(這條新聞標題、內容是台文)」, or, for
  stories without a section (where PTS's Taigi stories end up), by typical Taigi words
  (佇、毋、袂、佮、攏…). On January 2026 this caught all 31 Taigi stories in the sample, and
  no Mandarin story from any outlet. PTS's 2021 Taigi stories carry a section and no note, so
  a stricter check applies to every story: at least 3 *different* Taigi markers (佇、袂、佮、咱、
  湠、今仔日…), or 2 at 2.5+ per 1,000 characters. On the 2021-01/02 samples this caught 94
  PTS stories and no story from any other outlet.
- it is not an error page served with status 200 ("soft 404"), recognised by its title or by a
  short body such as "頁面被移除或者是不存在".

This keeps the sample uniform over time even though the discovery methods differ.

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

1. **Coverage table and coverage check:** every outlet should reach the target in every day
   (pilot) or week (dataset). If an outlet falls short, check its hit rate and fetch problems. You may need to raise `--attempt-factor` or
   adjust that outlet's `seq_ranges` / `ids_per_day_guess` in `twnews/outlets.py`.
2. **"date found via":** `jsonld` or `meta:` is reliable. A lot of `text_regex` or
   `trafilatura(date only)` means dates are guessed, so spot-check them.
3. **"short" and "low CJK":** these suggest boilerplate, video-only pages or extraction
   failures. Open a few `final_url`s and compare them with the stored text.
4. **No section:** section labels feed the stratification. If one outlet is mostly missing
   them, we can add a site-specific rule.
5. **Non-news items** (lottery numbers, horoscopes, quizzes) are not filtered yet. Note what you
   see so we can exclude them by URL pattern or section.

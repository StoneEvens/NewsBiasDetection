"""Fetch the articles of the Chinese news framing dataset (Cook et al. 2025).

The dataset (steps/s4_frames/resources/framing/chinese_news_framing_dataset.csv) has only links and frame labels.
This tool downloads each article, extracts its text with the fetcher's own extractor
(so the text is cleaned the same way as the Taiwanese articles), converts it to Traditional
Chinese with Taiwanese vocabulary, and stores everything in a local SQLite file.

    python tools/cook_collection/fetch_framing_dataset.py                 # fetch everything not fetched yet
    python tools/cook_collection/fetch_framing_dataset.py --retry-failed  # also retry links that failed before
    python tools/cook_collection/fetch_framing_dataset.py --limit 10      # quick try
    python tools/cook_collection/fetch_framing_dataset.py --reconvert     # redo only the Simplified->Traditional
                                                          # conversion from the stored originals

For every link it tries, in order:
  1. the outlet's Traditional-Chinese version, where one exists at a predictable address
     (NTD and Epoch Times: /gb/ -> /b5/; BBC: /zhongwen/simp/ -> /zhongwen/trad/);
  2. the link itself;
  3. the Internet Archive's copy (for closed sites such as Reuters' Chinese site).
Text from a Simplified page is converted with OpenCC "s2tw": characters only, Taiwan standard
forms, words unchanged. ("s2twp" would also swap mainland vocabulary for Taiwanese words, e.g.
信息 -> 資訊, but it sometimes picks the wrong one, 扩展 -> 擴充套件, and word choice is what the
framing analysis measures, so it is not the default.) The original text is kept too.

Output (in data/cook_collection/, never commit: the text is copyrighted)
  framing_articles.sqlite   one row per link: frames, split, status, source, title, text
  fetch_report.csv          per link: what worked, what failed, and flags to check
Requests are polite: robots.txt is respected and each site is contacted at most once every
--delay seconds. Re-running only processes links that are not fetched yet.
"""
import argparse
import csv
import gzip
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit

HERE = Path(__file__).resolve().parent.parent.parent
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
PAYWALLED = ("cn.nytimes.com", "cn.ft.com")
MIN_CJK = 200            # fewer Chinese characters than this = probably not the article

SCHEMA = """
CREATE TABLE IF NOT EXISTS framing_articles (
  url TEXT PRIMARY KEY,         -- link as given in the dataset
  split TEXT, frames TEXT, annotator_1 TEXT, annotator_2 TEXT,
  status TEXT,                  -- ok | short | failed
  source TEXT,                  -- traditional_variant | live | wayback
  fetched_url TEXT, http_status INTEGER, error TEXT,
  title TEXT, text TEXT,        -- Traditional Chinese (converted unless already Traditional)
  title_original TEXT, text_original TEXT,
  converted INTEGER,            -- 1 = converted from Simplified with OpenCC (see conversion)
  n_cjk INTEGER, published_at TEXT, flags TEXT,
  html_gz BLOB,                 -- the page, compressed, so text can be re-extracted offline
  fetched_at TEXT,
  conversion TEXT               -- OpenCC configuration used (s2tw or s2twp), if converted
);
"""


def load_fetcher(fetcher_dir):
    sys.path.insert(0, str(fetcher_dir))
    try:
        from twnews.extract import extract
        from twnews.http import PoliteClient
    except ImportError as e:
        sys.exit(f"Could not import the fetcher from {fetcher_dir} ({e}). Use --fetcher-dir.")
    return PoliteClient, extract


def load_converter(name="s2tw"):
    try:
        from opencc import OpenCC
    except ImportError:
        sys.exit("OpenCC is missing: pip install opencc-python-reimplemented")
    for cfg in (name, name + ".json"):
        try:
            return OpenCC(cfg).convert
        except Exception:
            continue
    sys.exit(f"OpenCC is installed but has no {name} configuration")


def traditional_variant(url):
    """Address of the outlet's Traditional-Chinese version, if it has a predictable one."""
    host = urlsplit(url).netloc
    if host in ("www.ntdtv.com", "www.epochtimes.com") and "/gb/" in url:
        return url.replace("/gb/", "/b5/", 1)
    if host == "www.bbc.com" and "/zhongwen/simp/" in url:
        return url.replace("/zhongwen/simp/", "/zhongwen/trad/", 1)
    return None


def _url_variants(url):
    """The same link written the ways the archive may have stored it."""
    out = [url]
    if url.startswith("http://"):
        out.append("https://" + url[7:])
    elif url.startswith("https://"):
        out.append("http://" + url[8:])
    base = url.split("?", 1)[0]
    if base != url:
        out.append(base)
    return list(dict.fromkeys(out))


def wayback_url(client, url):
    """An Internet Archive snapshot of the page, as the raw archived page (id_), or None.

    The 'available' API often answers "no snapshot" for pages that are archived, so the CDX
    index is asked as well (newest successful capture first)."""
    import json
    for u in _url_variants(url):
        r = client.get("https://archive.org/wayback/available?url=" + quote(u, safe=""))
        if r.ok:
            try:
                snap = json.loads(r.text).get("archived_snapshots", {}).get("closest") or {}
            except ValueError:
                snap = {}
            if snap.get("available") and snap.get("timestamp"):
                return f"https://web.archive.org/web/{snap['timestamp']}id_/{u}"
        r = client.get("https://web.archive.org/cdx/search/cdx?output=json&fl=timestamp,original"
                       "&filter=statuscode:200&limit=-3&url=" + quote(u, safe=""))
        if r.ok:
            try:
                rows = json.loads(r.text or "[]")
            except ValueError:
                rows = []
            caps = [x for x in rows[1:] if len(x) >= 2]       # rows[0] is the header
            if caps:
                ts, orig = caps[-1][0], caps[-1][1]
                return f"https://web.archive.org/web/{ts}id_/{orig}"
    return None


def n_cjk(s):
    return len(CJK.findall(s or ""))


def try_fetch(client, extract, url):
    r = client.get(url)
    if not r.ok:
        return None, r
    rec = extract(r.text, r.url)
    return rec, r


def process(row, client, extract, to_tw, use_wayback):
    url = row["web_link"]
    attempts = []
    tv = traditional_variant(url)
    if tv:
        attempts.append(("traditional_variant", tv))
    attempts.append(("live", url))
    best, last = None, None
    for source, u in attempts + ([("wayback", None)] if use_wayback else []):
        if source == "wayback":
            u = wayback_url(client, url)
            if not u:
                if last is not None:
                    s_, u_, resp_ = last
                    err = getattr(resp_, "error", None) or f"http_{getattr(resp_, 'status', '?')}"
                    last = (s_, u_, type("R", (), {"status": getattr(resp_, "status", None),
                                                   "error": f"{err}; no_archive_copy"})())
                break
        rec, resp = try_fetch(client, extract, u)
        last = (source, u, resp)
        if rec and n_cjk(rec.get("text")) >= MIN_CJK:
            best = (source, u, resp, rec)
            break
        if rec and rec.get("text") and best is None:
            best = (source, u, resp, rec)      # keep a short result in case nothing better
    out = {"url": url, "split": row.get("dataset_splits"), "frames": row.get("frames"),
           "annotator_1": row.get("annotator_1"), "annotator_2": row.get("annotator_2"),
           "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if best is None:
        source, u, resp = last if last else ("live", url, None)
        out.update(status="failed", source=source, fetched_url=u,
                   http_status=getattr(resp, "status", None),
                   error=(getattr(resp, "error", None) or f"http_{getattr(resp, 'status', '?')}"),
                   flags="")
        return out
    source, u, resp, rec = best
    text, title = rec.get("text") or "", rec.get("title") or ""
    converted = source != "traditional_variant"
    flags = []
    if urlsplit(url).netloc in PAYWALLED:
        flags.append("paywalled_site_check_text")
    if source == "wayback":
        flags.append("from_archive")
    k = n_cjk(text)
    if k < MIN_CJK:
        flags.append("short_text")
    out.update(status="ok" if k >= MIN_CJK else "short", source=source, fetched_url=u,
               http_status=resp.status, error=None,
               title_original=title, text_original=text,
               title=to_tw(title) if converted else title, text=to_tw(text) if converted else text,
               converted=int(converted), conversion=getattr(to_tw, "name", None) if converted else None,
               n_cjk=k, published_at=rec.get("published_at"),
               flags=";".join(flags), html_gz=gzip.compress(resp.text.encode("utf-8")))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(HERE / "steps" / "s4_frames" / "resources" / "framing" / "chinese_news_framing_dataset.csv"))
    p.add_argument("--out", default=str(HERE / "data" / "cook_collection" / "framing_articles.sqlite"))
    p.add_argument("--fetcher-dir", default=str(HERE / "tools" / "news_collection"))
    p.add_argument("--delay", type=float, default=3.0, help="seconds between requests to one site")
    p.add_argument("--contact", default="", help="e-mail or URL put in the User-Agent (recommended)")
    p.add_argument("--no-wayback", action="store_true", help="don't use the Internet Archive")
    p.add_argument("--retry-failed", action="store_true", help="also retry failed and short links")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--convert", choices=["s2tw", "s2twp"], default="s2tw",
                   help="OpenCC conversion for Simplified pages (default s2tw: characters only)")
    p.add_argument("--reconvert", action="store_true",
                   help="only redo the conversion of stored articles with --convert, no fetching")
    a = p.parse_args(argv)

    conv = load_converter(a.convert)

    def to_tw(t):
        return conv(t) if t else t
    to_tw.name = a.convert

    if a.reconvert:
        reconvert(Path(a.out), to_tw)
        return
    PoliteClient, extract = load_fetcher(Path(a.fetcher_dir))
    ua = "NewsBiasDetectionProgram research crawler" + (f" (+{a.contact})" if a.contact else "")
    client = PoliteClient(user_agent=ua, delay=a.delay, max_retries=2)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out)
    con.executescript(SCHEMA)
    upgrade(con)
    done = {u for (u, s) in con.execute("SELECT url, status FROM framing_articles")
            if s == "ok" or (s in ("failed", "short") and not a.retry_failed)}
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["web_link"] not in done]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(done)} links already processed, {len(rows)} to fetch "
          f"(about {len(rows) * a.delay / 60:.0f}+ min at {a.delay:g}s per request per site)")
    cols = [c[1] for c in con.execute("PRAGMA table_info(framing_articles)")]
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        try:
            rec = process(row, client, extract, to_tw, not a.no_wayback)
        except Exception as e:          # never lose the whole run to one odd page
            rec = {"url": row["web_link"], "split": row.get("dataset_splits"),
                   "frames": row.get("frames"), "status": "failed", "error": repr(e)[:300]}
        con.execute(f"INSERT OR REPLACE INTO framing_articles ({','.join(cols)}) VALUES "
                    f"({','.join('?' * len(cols))})", [rec.get(c) for c in cols])
        con.commit()
        print(f"[{i}/{len(rows)}] {rec['status']:6} {rec.get('source') or '':19} "
              f"{rec.get('n_cjk') or 0:6} chars  {row['web_link'][:80]}")
    write_report(con, out.parent / "fetch_report.csv")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Report: {out.parent / 'fetch_report.csv'}")


def upgrade(con):
    """Add columns introduced after a database was first created."""
    have = {c[1] for c in con.execute("PRAGMA table_info(framing_articles)")}
    if "conversion" not in have:
        con.execute("ALTER TABLE framing_articles ADD COLUMN conversion TEXT")
        con.execute("UPDATE framing_articles SET conversion='s2twp' WHERE converted=1")
        con.commit()


def reconvert(path, to_tw):
    if not path.exists():
        sys.exit(f"{path} not found")
    con = sqlite3.connect(path)
    upgrade(con)
    rows = con.execute("""SELECT url, title_original, text_original FROM framing_articles
                          WHERE converted=1 AND text_original IS NOT NULL""").fetchall()
    changed = 0
    for url, t0, x0 in rows:
        old = con.execute("SELECT text FROM framing_articles WHERE url=?", (url,)).fetchone()[0]
        new = to_tw(x0)
        changed += new != old
        con.execute("UPDATE framing_articles SET title=?, text=?, conversion=? WHERE url=?",
                    (to_tw(t0), new, to_tw.name, url))
    con.commit()
    print(f"Re-converted {len(rows)} articles with OpenCC {to_tw.name} "
          f"({changed} texts changed; pages fetched in Traditional were left as they are).")


def write_report(con, path):
    q = """SELECT url, split, status, source, n_cjk, flags, error, fetched_url, title
           FROM framing_articles ORDER BY status, url"""
    rows = con.execute(q).fetchall()
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["url", "split", "status", "source", "chinese_chars", "flags", "error",
                    "fetched_url", "title"])
        w.writerows(rows)
    from collections import Counter
    by = Counter((urlsplit(r[0]).netloc, r[2]) for r in rows)
    hosts = sorted({h for h, _ in by})
    print(f"\n{'site':30} {'ok':>4} {'short':>6} {'failed':>7}")
    for h in hosts:
        print(f"{h:30} {by[(h, 'ok')]:4} {by[(h, 'short')]:6} {by[(h, 'failed')]:7}")
    tot = Counter(r[2] for r in rows)
    print(f"{'TOTAL':30} {tot['ok']:4} {tot['short']:6} {tot['failed']:7}")


if __name__ == "__main__":
    main()

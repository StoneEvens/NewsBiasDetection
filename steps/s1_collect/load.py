"""S1 (load) (python run.py load): pick the article sample from the fetcher's database.

The articles are the ones the news collector (tools/news_collection/) has already collected; nothing is
downloaded. The sample is picked exactly as the fetcher's own report.py picks it:
  1. for every month and outlet, the run that completed it (else the latest run that
     included the outlet)                                       -> report.select_parts()
  2. only articles that pass the fetcher's usable() check: long enough, has a title,
     Mandarin Chinese, not Taigi                                -> twnews.collector.usable()
The fetcher's code is imported rather than copied, so the two programs cannot disagree.
The database is opened read-only.

Settings (config.yaml):
    fetcher.dir        the fetcher's folder (its code is imported from here)
    fetcher.database   its SQLite database
    load.months        "2026-01", "2026-01..2026-03", or empty for every month collected
    load.per_month     at most this many usable articles per month, the same number per outlet
                       (empty = every article; Plan 1b)
    load.full_months   months kept whole even when per_month is set, e.g. ["2026-01"]
    load.seed          the random order per month and outlet (fixed, so a larger per_month
                       later keeps every article chosen now)

Output (output/<dataset>/s1/):
    articles.jsonl.gz  one JSON object per article: doc_id (URL), outlet, month, pub_day,
                       section, title, text. The input for the next steps.
    articles_meta.csv  the same without the text, to open in Excel
    summary.csv        per outlet and month: the run used, articles sampled, kept, and how
                       many were left out for each reason
"""
import argparse
import sqlite3
import sys
from collections import Counter

import pandas as pd

from common.config import log, write_jsonl_gz

REASONS = ["too_short", "no_title", "not_chinese", "taigi"]


def import_fetcher(fetcher_dir):
    """Import the fetcher's report and collector modules from its folder."""
    if not fetcher_dir.is_dir():
        raise RuntimeError(f"Fetcher folder not found: {fetcher_dir} (setting fetcher.dir)")
    if str(fetcher_dir) not in sys.path:
        sys.path.insert(0, str(fetcher_dir))
    try:
        import report
        from twnews import collector
    except ImportError as e:
        raise RuntimeError(
            f"Could not import the fetcher's code from {fetcher_dir} ({e}). Install its "
            f"requirements in this environment: pip install -r \"{fetcher_dir / 'requirements.txt'}\""
        ) from e
    return report, collector


def drop_reason(collector, r):
    """Why the fetcher's usable() rejects an article (None = usable). Same tests, same order."""
    if (r["n_chars"] or 0) < collector.MIN_TEXT_CHARS:
        return "too_short"
    if not r["title"]:
        return "no_title"
    if not collector.is_chinese(r["lang"], r["text"]):
        return "not_chinese"
    if collector.is_taigi(r["text"], r["section"]):
        return "taigi"
    return None


def all_months(con):
    labels = [r[0] for r in con.execute(
        "SELECT DISTINCT label FROM runs WHERE label IS NOT NULL AND label != '' ORDER BY label")]
    if not labels:
        raise RuntimeError("The database has no monthly runs (runs.label is empty everywhere)")
    return f"{labels[0]}..{labels[-1]}"


def select_articles(cfg):
    """Return (articles, summary) as DataFrames."""
    fcfg = cfg.get("fetcher") or {}
    report, collector = import_fetcher(cfg.path(fcfg.get("dir", "tools/news_collection")))
    db_path = cfg.path(fcfg.get("database", "data/news_collection/news.sqlite"))
    if not db_path.exists():
        raise RuntimeError(f"Database not found: {db_path} (setting fetcher.database)")
    con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        months = (cfg.get("load") or {}).get("months") or all_months(con)
        try:
            parts, _ = report.select_parts(con, argparse.Namespace(month=str(months), run=None))
        except SystemExit as e:              # the fetcher exits when it finds no runs
            raise RuntimeError(f"No runs found for months {months}: {e}") from e
        chosen = {(p["run"]["run_id"], p["outlet"]): p["col"] for p in parts}
        run_ids = sorted({r for r, _ in chosen})
        qs = ",".join("?" * len(run_ids))
        rows = con.execute(f"""
            SELECT s.run_id, s.outlet, a.url, a.pub_day, a.section, a.title, a.text,
                   a.n_chars, a.lang
            FROM samples s JOIN articles a ON a.url = s.url
            WHERE s.run_id IN ({qs})
            ORDER BY s.outlet, a.pub_day, a.url""", run_ids).fetchall()
    finally:
        con.close()

    keep, counts = [], {k: Counter() for k in chosen}
    for r in rows:
        key = (r["run_id"], r["outlet"])
        if key not in chosen:                # another run covers this outlet and month
            continue
        reason = drop_reason(collector, r)
        ok = collector.usable(r["n_chars"], r["title"], r["lang"], r["text"], r["section"])
        if ok != (reason is None):           # the fetcher changed its rules: stop, don't guess
            raise RuntimeError(f"The fetcher's usable() disagrees with this step's reasons for "
                               f"{r['url']}; update drop_reason() in steps/s1_collect/load.py")
        counts[key]["sampled"] += 1
        counts[key][reason or "kept"] += 1
        if ok:
            keep.append({"doc_id": r["url"], "outlet": r["outlet"], "month": chosen[key],
                         "pub_day": r["pub_day"], "section": r["section"] or "",
                         "title": r["title"], "text": r["text"], "n_chars": r["n_chars"],
                         "run_id": r["run_id"]})
    summary = pd.DataFrame([
        {"outlet": o, "month": chosen[(run, o)], "run_id": run,
         "sampled": c["sampled"], "kept": c["kept"], **{f"dropped_{k}": c[k] for k in REASONS}}
        for (run, o), c in counts.items()]).sort_values(["outlet", "month"])
    return pd.DataFrame(keep), summary


def cap_per_month(articles, per_month, full_months=(), seed=42):
    """At most per_month articles in each month not in full_months, per_month // outlets per
    outlet (the remainder to the first outlets in alphabetical order). Each month and outlet
    has its own fixed random order, so a larger per_month keeps every article chosen now."""
    if not per_month:
        return articles
    full = {str(m) for m in (full_months or [])}
    parts = []
    for month, g in articles.groupby("month", sort=True):
        if str(month) in full:
            parts.append(g)
            continue
        outlets = sorted(g["outlet"].unique())
        quota = {o: per_month // len(outlets) + (i < per_month % len(outlets)) for i, o in enumerate(outlets)}
        for o, go in g.groupby("outlet", sort=True):
            key = sum(ord(c) for c in f"{month}|{o}")
            parts.append(go.sample(frac=1, random_state=(seed * 100003 + key) % (1 << 31)).head(quota[o]))
    return pd.concat(parts).sort_values(["outlet", "pub_day", "doc_id"]).reset_index(drop=True)


def run_load(cfg):
    if cfg.dataset == "cook":                     # Cook et al.'s coded articles (Plan D)
        from steps.s1_collect.cook import run_load_cook
        return run_load_cook(cfg)
    out = cfg.step_dir("load")
    articles, summary = select_articles(cfg)
    if articles.empty:
        raise RuntimeError("No usable articles were selected")
    dup = articles["doc_id"].duplicated()
    if dup.any():                            # the same URL sampled for two outlets or months
        log.warning("%d articles appear twice; keeping the first", int(dup.sum()))
        articles = articles[~dup]
    lcfg = cfg.get("load") or {}
    if lcfg.get("per_month"):
        before = len(articles)
        articles = cap_per_month(articles, int(lcfg["per_month"]), lcfg.get("full_months") or [],
                                 int(lcfg.get("seed", 42)))
        summary = summary.merge(articles.groupby(["outlet", "month"]).size().rename("in_corpus").reset_index(),
                                on=["outlet", "month"], how="left").fillna({"in_corpus": 0})
        log.info("Capped at %s per month (whole: %s): %d of %d usable articles",
                 lcfg["per_month"], ", ".join(map(str, lcfg.get("full_months") or [])) or "none",
                 len(articles), before)
    n = write_jsonl_gz(out / "articles.jsonl.gz", articles.to_dict("records"))
    articles.drop(columns=["text"]).to_csv(out / "articles_meta.csv", index=False,
                                           encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    per = articles.groupby("outlet").size()
    log.info("Months: %s", ", ".join(sorted(articles["month"].unique())))
    log.info("Articles per outlet: %s", ", ".join(f"{o} {k}" for o, k in per.items()))
    dropped = summary[[f"dropped_{k}" for k in REASONS]].sum()
    if dropped.sum():
        log.info("Left out by the fetcher's rules: %s",
                 ", ".join(f"{k[8:]} {v}" for k, v in dropped.items() if v))
    log.info("Saved %d articles to %s", n, out)
    return articles, summary

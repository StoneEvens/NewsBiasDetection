"""Quality report plus CSV/JSONL export of the sampled articles.

    python tools/news_collection/report.py                                   # latest run in pilot.sqlite
    python tools/news_collection/report.py --run 20261001-153000 --db pilot.sqlite
    python tools/news_collection/report.py --db news.sqlite --month 2026-01..2026-09   # the whole dataset

With --month, each (month, outlet) uses the run that completed it, or else its latest run, and
the report checks that every week of every month reached its target.
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date

from twnews.collector import usable
from twnews.outlets import OUTLETS
from twnews.strata import parse_months, strata_for_run

FLAG_SHORT = 150         # body shorter than this is suspicious for a news story
FLAG_CJK = 0.5           # less than half CJK characters suggests boilerplate/English


# 讀取某次執行的欄位，舊版資料庫沒有的欄位以 None 代替。
def col(run, name):
    return run[name] if name in run.keys() else None


# 依參數選出要納入報告的（欄位標籤, 執行, 媒體）組合：單次執行，或每月每家媒體各取一次執行。
def select_parts(con, a) -> tuple[list[dict], str]:
    if not a.month:
        run = (con.execute("SELECT * FROM runs WHERE run_id=?", (a.run,)).fetchone() if a.run else
               con.execute("SELECT * FROM runs ORDER BY started_at DESC, rowid DESC LIMIT 1").fetchone())
        if run is None:
            sys.exit("no run found")
        title = f"Report — run {run['run_id']}" + (f" ({col(run, 'label')})" if col(run, "label") else "")
        return [{"col": None, "run": run, "outlet": k} for k in run["outlets"].split(",")], title

    parts, missing = [], []
    for y, m in parse_months(a.month):
        label = f"{y}-{m:02d}"
        runs = con.execute("SELECT * FROM runs WHERE label=? ORDER BY started_at, rowid", (label,)).fetchall()
        chosen: dict[str, sqlite3.Row] = {}
        for r in runs:                       # latest run that included the outlet ...
            for o in r["outlets"].split(","):
                chosen[o] = r
        for r in runs:                       # ... unless a run completed it (latest such run wins)
            if r["finished_at"]:
                for o in filter(None, (col(r, "done_outlets") or "").split(",")):
                    chosen[o] = r
        if not chosen:
            missing.append(label)
        for o in sorted(chosen, key=list(OUTLETS).index):
            parts.append({"col": label, "run": chosen[o], "outlet": o})
    if not parts:
        sys.exit(f"no runs found for {a.month}")
    title = f"Dataset report — {a.month}" + (f" (no runs yet for {', '.join(missing)})" if missing else "")
    return parts, title


# 讀取報告資料，產生品質報告（Markdown）並匯出 CSV 與 JSONL 樣本檔。
def main(argv=None) -> int:
    # Windows consoles default to a legacy code page; never crash on a rare character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default="data/news_collection/pilot.sqlite")
    p.add_argument("--run", default=None, help="run id (default: latest)")
    p.add_argument("--month", default=None, help="YYYY-MM or YYYY-MM..YYYY-MM: combine monthly runs")
    p.add_argument("--out", default=None,
                   help="prefix for report/CSV/JSONL files (default: data/news_collection/exports/pilot, or data/news_collection/exports/dataset with --month)")
    a = p.parse_args(argv)
    out_prefix = a.out or ("data/news_collection/exports/dataset" if a.month else "data/news_collection/exports/pilot")
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)

    con = sqlite3.connect(a.db)
    con.row_factory = sqlite3.Row
    parts, title = select_parts(con, a)
    run_ids = sorted({pt["run"]["run_id"] for pt in parts})
    wanted = {(pt["run"]["run_id"], pt["outlet"]) for pt in parts}
    qs = ",".join("?" * len(run_ids))
    rows = [r for r in con.execute(f"""
        SELECT s.run_id, s.outlet, s.pub_day, a.url, a.final_url, a.title, a.section, a.author,
               a.published_at, a.date_source, a.n_chars, a.cjk_ratio, a.text, a.lang
        FROM samples s JOIN articles a ON a.url = s.url
        WHERE s.run_id IN ({qs}) ORDER BY s.outlet, a.published_at""", run_ids)
            if (r["run_id"], r["outlet"]) in wanted]
    # Samples taken under older rules may include articles the current rules exclude (e.g. PTS's
    # Taigi stories before they were recognised); leave them out so the coverage check shows the gap.
    n_before = len(rows)
    rows = [r for r in rows if usable(r["n_chars"], r["title"], r["lang"], r["text"], r["section"])]
    dropped = n_before - len(rows)
    logs = [l for l in con.execute(f"""SELECT run_id, outlet, purpose, status, error, outcome
                                       FROM fetch_log WHERE run_id IN ({qs})""", run_ids)
            if (l["run_id"], l["outlet"]) in wanted]

    outlets = list(dict.fromkeys(pt["outlet"] for pt in parts))
    by_outlet, by_part, log_by = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        by_outlet[r["outlet"]].append(r)
        by_part[(r["run_id"], r["outlet"])].append(r)
    for l in logs:
        log_by[l["outlet"]].append(l)

    # Per (column, outlet): the strata, how many were kept in each, and which fell short.
    cells, shortfalls = {}, []
    for pt in parts:
        run = pt["run"]
        unit = col(run, "unit") or "day"
        quota = col(run, "quota") or run["per_day"]
        strata = strata_for_run(date.fromisoformat(run["window_start"]),
                                date.fromisoformat(run["window_end"]), unit, quota)
        day_to = {d: s.label for s in strata for d in s.days()}
        c = Counter(day_to.get(r["pub_day"]) for r in by_part[(run["run_id"], pt["outlet"])])
        cells[(pt["col"], pt["outlet"])] = (strata, c)
        for s in strata:
            if c.get(s.label, 0) < s.quota:
                shortfalls.append(f"{pt['outlet']} {pt['col'] or ''} {s.label}: "
                                  f"{c.get(s.label, 0)}/{s.quota}".replace("  ", " "))

    out = [f"# {title}", ""]
    if dropped:
        out += [f"*{dropped} sampled articles no longer meet the language rules (e.g. Taigi stories) "
                "and are left out; re-run the same collect.py command to top them up.*", ""]
    # 1. coverage matrix
    if not a.month:
        run = parts[0]["run"]
        strata = cells[(None, outlets[0])][0]
        unit = col(run, "unit") or "day"
        quota = col(run, "quota") or run["per_day"]
        out += [f"Window {run['window_start']} to {run['window_end']}, target {quota} per outlet "
                f"per {unit}" + (" (weeks cut by the month's edge get a proportional share)"
                                 if unit == "week" else "") + ".", "",
                f"## Sampled articles per {unit}", "",
                "| outlet | " + " | ".join(s.label[5:] if unit == "day" else s.label for s in strata)
                + " | total |", "|---|" + "---|" * (len(strata) + 1),
                "| *target* | " + " | ".join(str(s.quota) for s in strata)
                + f" | {sum(s.quota for s in strata)} |"]
        for k in outlets:
            st, c = cells[(None, k)]
            out.append(f"| {k} | " + " | ".join(str(c.get(s.label, 0)) for s in st)
                       + f" | {sum(c.get(s.label, 0) for s in st)} |")
    else:
        months = list(dict.fromkeys(pt["col"] for pt in parts))
        out += ["Each cell: sampled / target articles for that outlet and month.", "",
                "## Sampled articles per month", "",
                "| outlet | " + " | ".join(months) + " | total |", "|---|" + "---|" * (len(months) + 1)]
        for k in outlets:
            line, tot = [], 0
            for mo in months:
                if (mo, k) not in cells:
                    line.append("–")
                    continue
                st, c = cells[(mo, k)]
                got = sum(c.get(s.label, 0) for s in st)
                tot += got
                line.append(f"{got}/{sum(s.quota for s in st)}")
            out.append(f"| {k} | " + " | ".join(line) + f" | {tot} |")
    out += ["", "**Coverage check:** " + ("every stratum reached its target." if not shortfalls else
            f"{len(shortfalls)} {'stratum' if len(shortfalls) == 1 else 'strata'} short of target:")]
    out += [f"- {s}" for s in shortfalls[:40]]
    if len(shortfalls) > 40:
        out.append(f"- … and {len(shortfalls) - 40} more")

    # 2. quality per outlet
    out += ["", "## Extraction quality", "",
            "| outlet | requests | hit rate | site errors | non-Chinese skipped | median chars | "
            "short (<150) | low CJK | no section | no author | date found via |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in outlets:
        rs, ls = by_outlet[key], log_by[key]
        sample_tries = [l for l in ls if l["purpose"] == "sample"]
        hits = sum(1 for l in sample_tries if l["outcome"] == "article")
        foreign = sum(1 for l in ls if l["outcome"] == "non_chinese")
        # Site errors: anything that is neither a page nor a clean "not found" (404/410).
        site_err = sum(1 for l in ls if l["status"] not in (200, 404, 410)
                       and l["error"] not in ("disallowed_by_robots", "missing"))
        hit = f"{hits / len(sample_tries):.0%}" if sample_tries else "–"
        n = len(rs) or 1
        med = int(statistics.median([r["n_chars"] for r in rs])) if rs else 0
        short = sum(1 for r in rs if r["n_chars"] < FLAG_SHORT)
        lowcjk = sum(1 for r in rs if (r["cjk_ratio"] or 0) < FLAG_CJK)
        nosec = sum(1 for r in rs if not r["section"])
        noauth = sum(1 for r in rs if not r["author"])
        src = Counter(r["date_source"] for r in rs).most_common(2)
        src_s = ", ".join(f"{k} {v}" for k, v in src) or "–"
        out.append(f"| {key} | {len(ls)} | {hit} | {site_err} | {foreign} | {med} | {short} | {lowcjk} | "
                   f"{nosec / n:.0%} | {noauth / n:.0%} | {src_s} |")

    # 3. problems seen in the fetch log
    out += ["", "## Fetch problems", ""]
    any_problem = False
    for key in outlets:
        errs = Counter((l["status"], l["error"]) for l in log_by[key] if l["outcome"] != "article"
                       and l["purpose"] in ("sample", "probe"))
        if errs:
            any_problem = True
            top = ", ".join(f"{s or ''} {e or ''}".strip() + f" ×{n}" for (s, e), n in errs.most_common(4))
            out.append(f"- **{key}**: {top}")
        if any(l["error"] == "disallowed_by_robots" for l in log_by[key]):
            out.append(f"- **{key}**: some URLs were skipped because robots.txt disallows them")
    if not any_problem:
        out.append("- none")
    out += ["", "(404/410 misses are expected: the sampler tries IDs that may not exist or fall outside "
            "the window. Anything else (403, 429, 5xx, status 0 = timeout or dropped connection) is a "
            "site error; a few are normal, many mean the site was refusing or failing requests. "
            "\"Non-Chinese skipped\" counts pages not in Mandarin, e.g. PTS's Indonesian, Thai, "
            "Vietnamese and English services and its Taigi (台語文) stories; they are stored but never sampled.)"]

    # 4. sections and example titles, for eyeballing
    out += ["", "## Sections and example titles", ""]
    for key in outlets:
        rs = by_outlet[key]
        secs = Counter(r["section"] or "(none)" for r in rs).most_common(8)
        out.append(f"### {key} — {OUTLETS[key]['name']}")
        out.append("Sections: " + (", ".join(f"{s} {n}" for s, n in secs) or "(no articles)"))
        for r in rs[:: max(1, len(rs) // 5)][:5]:
            out.append(f"- {r['published_at'][:16] if r['published_at'] else '?'} "
                       f"[{r['section'] or '-'}] {r['title']}  ({r['n_chars']} chars)")
        out.append("")

    report = "\n".join(out)
    with open(f"{out_prefix}_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    # exports (keep these private: they contain full article text)
    fields = ["outlet", "pub_day", "published_at", "section", "title", "author", "n_chars",
              "cjk_ratio", "date_source", "url", "final_url", "run_id"]
    with open(f"{out_prefix}_sample.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["camp", "medium"])
        w.writeheader()
        for r in rows:
            d = {k: r[k] for k in fields}
            d.update(camp=OUTLETS[r["outlet"]]["camp"], medium=OUTLETS[r["outlet"]]["medium"])
            w.writerow(d)
    with open(f"{out_prefix}_sample.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            d = {k: r[k] for k in fields + ["text"]}
            d.update(camp=OUTLETS[r["outlet"]]["camp"], medium=OUTLETS[r["outlet"]]["medium"])
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(report)
    print(f"\nWrote {out_prefix}_report.md, {out_prefix}_sample.csv (metadata), "
          f"{out_prefix}_sample.jsonl (with text): {len(rows)} articles")
    return 0


if __name__ == "__main__":
    sys.exit(main())

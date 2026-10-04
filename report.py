"""Quality report for a pilot run, plus CSV/JSONL export of the sampled articles.

    python report.py                 # latest run in pilot.sqlite
    python report.py --run 20261001-153000 --db pilot.sqlite
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta

from twnews.outlets import OUTLETS

FLAG_SHORT = 150         # body shorter than this is suspicious for a news story
FLAG_CJK = 0.5           # less than half CJK characters suggests boilerplate/English


# 讀取最近一次執行的資料，產生品質報告（Markdown）並匯出 CSV 與 JSONL 樣本檔。
def main(argv=None) -> int:
    # Windows consoles default to a legacy code page; never crash on a rare character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="pilot.sqlite")
    p.add_argument("--run", default=None, help="run id (default: latest)")
    p.add_argument("--out", default="pilot", help="prefix for report/CSV/JSONL files")
    a = p.parse_args(argv)

    con = sqlite3.connect(a.db)
    con.row_factory = sqlite3.Row
    run = (con.execute("SELECT * FROM runs WHERE run_id=?", (a.run,)).fetchone() if a.run else
           con.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone())
    if run is None:
        sys.exit("no run found")
    rid = run["run_id"]
    start, end = date.fromisoformat(run["window_start"]), date.fromisoformat(run["window_end"])
    days = [(start + timedelta(d)).isoformat() for d in range((end - start).days + 1)]
    per_day = run["per_day"]

    rows = con.execute("""
        SELECT s.outlet, s.pub_day, a.url, a.final_url, a.title, a.section, a.author,
               a.published_at, a.date_source, a.n_chars, a.cjk_ratio, a.text
        FROM samples s JOIN articles a ON a.url = s.url
        WHERE s.run_id = ? ORDER BY s.outlet, a.published_at""", (rid,)).fetchall()
    logs = con.execute("""SELECT outlet, purpose, status, error, outcome FROM fetch_log
                          WHERE run_id = ?""", (rid,)).fetchall()

    by_outlet = defaultdict(list)
    for r in rows:
        by_outlet[r["outlet"]].append(r)
    log_by = defaultdict(list)
    for l in logs:
        log_by[l["outlet"]].append(l)

    out = [f"# Pilot report — run {rid}",
           f"Window {start} to {end}, target {per_day} per outlet per day "
           f"({per_day * len(days)} per outlet).", ""]

    # 1. coverage matrix
    out += ["## Sampled articles per day", "",
            "| outlet | " + " | ".join(d[5:] for d in days) + " | total |",
            "|---|" + "---|" * (len(days) + 1)]
    for key in run["outlets"].split(","):
        c = Counter(r["pub_day"] for r in by_outlet[key])
        cells = [str(c.get(d, 0)) for d in days]
        out.append(f"| {key} | " + " | ".join(cells) + f" | {sum(c.values())} |")

    # 2. quality per outlet
    out += ["", "## Extraction quality", "",
            "| outlet | requests | hit rate | non-Chinese skipped | median chars | short (<150) | "
            "low CJK | no section | no author | date found via |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for key in run["outlets"].split(","):
        rs, ls = by_outlet[key], log_by[key]
        sample_tries = [l for l in ls if l["purpose"] == "sample"]
        hits = sum(1 for l in sample_tries if l["outcome"] == "article")
        foreign = sum(1 for l in ls if l["outcome"] == "non_chinese")
        hit = f"{hits / len(sample_tries):.0%}" if sample_tries else "–"
        n = len(rs) or 1
        med = int(statistics.median([r["n_chars"] for r in rs])) if rs else 0
        short = sum(1 for r in rs if r["n_chars"] < FLAG_SHORT)
        lowcjk = sum(1 for r in rs if (r["cjk_ratio"] or 0) < FLAG_CJK)
        nosec = sum(1 for r in rs if not r["section"])
        noauth = sum(1 for r in rs if not r["author"])
        src = Counter(r["date_source"] for r in rs).most_common(2)
        src_s = ", ".join(f"{k} {v}" for k, v in src) or "–"
        out.append(f"| {key} | {len(ls)} | {hit} | {foreign} | {med} | {short} | {lowcjk} | "
                   f"{nosec / n:.0%} | {noauth / n:.0%} | {src_s} |")

    # 3. problems seen in the fetch log
    out += ["", "## Fetch problems", ""]
    any_problem = False
    for key in run["outlets"].split(","):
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
    out += ["", "(Misses are expected: the sampler tries IDs that may not exist or fall outside the week. "
            "\"Non-Chinese skipped\" counts pages in other languages, e.g. PTS's Indonesian, Thai, "
            "Vietnamese, English and Taigi services; they are stored but never sampled.)"]

    # 4. sections and example titles, for eyeballing
    out += ["", "## Sections and example titles", ""]
    for key in run["outlets"].split(","):
        rs = by_outlet[key]
        secs = Counter(r["section"] or "(none)" for r in rs).most_common(6)
        out.append(f"### {key} — {OUTLETS[key]['name']}")
        out.append("Sections: " + (", ".join(f"{s} {n}" for s, n in secs) or "(no articles)"))
        for r in rs[:: max(1, len(rs) // 5)][:5]:
            out.append(f"- {r['published_at'][:16] if r['published_at'] else '?'} "
                       f"[{r['section'] or '-'}] {r['title']}  ({r['n_chars']} chars)")
        out.append("")

    report = "\n".join(out)
    with open(f"{a.out}_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    # exports (keep these private: they contain full article text)
    fields = ["outlet", "pub_day", "published_at", "section", "title", "author", "n_chars",
              "cjk_ratio", "date_source", "url", "final_url"]
    with open(f"{a.out}_sample.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["camp", "medium"])
        w.writeheader()
        for r in rows:
            d = {k: r[k] for k in fields}
            d.update(camp=OUTLETS[r["outlet"]]["camp"], medium=OUTLETS[r["outlet"]]["medium"])
            w.writerow(d)
    with open(f"{a.out}_sample.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            d = {k: r[k] for k in fields + ["text"]}
            d.update(camp=OUTLETS[r["outlet"]]["camp"], medium=OUTLETS[r["outlet"]]["medium"])
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(report)
    print(f"\nWrote {a.out}_report.md, {a.out}_sample.csv (metadata), {a.out}_sample.jsonl (with text)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

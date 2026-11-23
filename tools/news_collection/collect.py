"""Collect a stratified random sample of news from Taiwanese outlets.

Pilot mode (a window of days, N articles per outlet per day):
    python tools/news_collection/collect.py --contact you@example.com
    python tools/news_collection/collect.py --contact you@example.com --start 2026-09-24 --end 2026-09-30 --per-day 15
    python tools/news_collection/collect.py --contact you@example.com --outlets pts,cna --per-day 3   # quick smoke test

Dataset mode (one calendar month at a time, N articles per outlet per week):
    python tools/news_collection/collect.py --contact you@example.com --db news.sqlite --month 2026-03
    python tools/news_collection/collect.py --contact you@example.com --db news.sqlite --month 2026-01..2026-09
    ... --upload gdrive:NewsBiasDetection     # move each month's raw HTML off the server

Months (and outlets within a month) that are already complete are skipped, so an interrupted
range can simply be started again with the same command.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

from twnews.collector import OutletCollector, usable
from twnews.db import DB
from twnews.extract import TPE
from twnews.http import PoliteClient
from twnews.outlets import OUTLETS
from twnews.strata import daily_strata, month_bounds, parse_months, weekly_strata
from twnews.upload import check_remote, find_rclone, upload_after_month

_print_lock = threading.Lock()


# 在終端機印出帶時間戳記的訊息（多執行緒時加鎖避免輸出混在一起）。
def log(msg: str) -> None:
    with _print_lock:
        print(f"{datetime.now(TPE):%m-%d %H:%M:%S} {msg}", flush=True)


# 回傳台北時間的今天日期（獨立成函式，方便測試時替換）。
def _today() -> date:
    return datetime.now(TPE).date()


# 讀取並檢查命令列參數。
def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--contact", required=True,
                   help="email or URL put in the User-Agent so site operators can reach you")
    enabled = [k for k, v in OUTLETS.items() if v.get("enabled", True)]
    p.add_argument("--outlets", default=",".join(enabled),
                   help=f"comma-separated subset of: {','.join(OUTLETS)} "
                        f"(default: {','.join(enabled)})")
    p.add_argument("--db", default="data/news_collection/pilot.sqlite", help="SQLite file (default data/news_collection/pilot.sqlite)")
    g = p.add_argument_group("pilot mode (days)")
    g.add_argument("--start", type=date.fromisoformat, default=None,
                   help="first day (Taipei time), default: 7 days ago")
    g.add_argument("--end", type=date.fromisoformat, default=None,
                   help="last day (inclusive), default: yesterday")
    g.add_argument("--per-day", type=int, default=15, help="articles per outlet per day (default 15)")
    g = p.add_argument_group("dataset mode (months)")
    g.add_argument("--month", default=None,
                   help="YYYY-MM, or a range YYYY-MM..YYYY-MM collected one month at a time")
    g.add_argument("--per-week", type=int, default=100,
                   help="articles per outlet per week (default 100; weeks cut by a month's "
                        "edge get a proportional share)")
    g.add_argument("--redo", action="store_true",
                   help="collect months/outlets again even if already complete")
    g = p.add_argument_group("raw HTML and off-site storage")
    g.add_argument("--html", choices=["db", "files", "none"], default=None,
                   help="where to keep raw HTML: in the database (pilot default), in one file per "
                        "month under --html-dir (dataset default), or not at all")
    g.add_argument("--html-dir", default="data/news_collection/html", help="folder for raw-HTML files (default data/news_collection/html)")
    g.add_argument("--upload", default=None, metavar="REMOTE:PATH",
                   help="after each month, move raw-HTML files to this rclone remote and back up "
                        "the database there, e.g. gdrive:NewsBiasDetection")
    g.add_argument("--rclone", default=None, help="path to the rclone program, if not on PATH")
    g = p.add_argument_group("politeness")
    g.add_argument("--delay", type=float, default=2.0, help="seconds between requests to one host")
    g.add_argument("--attempt-factor", type=int, default=6,
                   help="give up on an outlet after target*factor sample attempts")
    g.add_argument("--seed", type=int, default=None, help="random seed for a reproducible sample")
    a = p.parse_args(argv)

    a.keys = [k.strip() for k in a.outlets.split(",") if k.strip()]
    unknown = [k for k in a.keys if k not in OUTLETS]
    if unknown:
        p.error(f"unknown outlets: {unknown}")
    if a.month and (a.start or a.end):
        p.error("use either --month or --start/--end, not both")
    if a.month:
        try:
            a.months = parse_months(a.month)
        except ValueError as e:
            p.error(str(e))
    today = _today()
    a.today = today
    a.start = a.start or today - timedelta(days=7)
    a.end = a.end or today - timedelta(days=1)
    if a.end < a.start:
        p.error("--end is before --start")
    if a.html is None:
        a.html = "files" if a.month else "db"
    if a.upload and a.html == "db":
        p.error("--upload needs --html files or none (HTML kept in the database can't be moved off)")
    return a


# 從某月份以前的樣本中（或只從某一次執行），挑出在目前規則下仍然有效、且在各抽樣層名額內的文章。
def valid_prior(db, label, outlet, strata, run_id=None) -> list[dict]:
    day_to = {d: s.label for s in strata for d in s.days()}
    room = {s.label: s.quota for s in strata}
    seen, out = set(), []
    for smp in db.prior_samples(label, outlet, run_id):
        lab = day_to.get(smp["pub_day"])
        if (lab is None or room[lab] <= 0 or smp["final_url"] in seen
                or not usable(smp["n_chars"], smp["title"], smp["lang"], smp["text"], smp["section"])):
            continue
        seen.add(smp["final_url"])
        room[lab] -= 1
        out.append(smp)
    return out


# 執行一個時間範圍（試跑的一段日子或資料集的一個月）：每家媒體一個執行緒平行收集。
def run_window(a, client, db, keys, start, end, strata, label, unit, quota, full_period) -> dict:
    run_id = base = datetime.now(TPE).strftime("%Y%m%d-%H%M%S")
    n = 1
    while db.run_exists(run_id):   # two runs started within the same second
        n += 1
        run_id = f"{base}-{n}"
    db.start_run(run_id, start.isoformat(), end.isoformat(), a.per_day if unit == "day" else None,
                 keys, label=label, unit=unit, quota=quota)
    if a.html == "files":
        db.set_html_store("files", os.path.join(a.html_dir, f"{label or start.isoformat()}_{run_id}.sqlite"))
    else:
        db.set_html_store(a.html)
    seed = a.seed if a.seed is not None else int(run_id.replace("-", ""))
    target = sum(s.quota for s in strata)
    log(f"run {run_id}: {label or ''} {start}..{end}, {len(strata)} {unit}s, {target} articles "
        f"per outlet, outlets={keys}, seed={seed}")

    collectors = [OutletCollector(k, OUTLETS[k], client, db, run_id, start, end, a.per_day,
                                  a.attempt_factor, seed=seed + i, log=log, strata=strata)
                  for i, k in enumerate(keys)]
    if label and not a.redo:   # top up: keep earlier articles that are still valid
        for c in collectors:
            n = c.preload(valid_prior(db, label, c.key, strata))
            if n:
                log(f"[{c.key}] kept {n} valid articles from earlier runs; topping up "
                    f"{c.target - n} more")
    # One thread per outlet: outlets are different hosts, so they can run in parallel
    # while each host still sees at most one request every --delay seconds.
    with ThreadPoolExecutor(max_workers=len(collectors)) as ex:
        results = list(ex.map(lambda c: c.run(), collectors))
    db.close_html_store()

    lines, done = [], []
    for r in results:
        got = sum(r["kept"].values())
        short = [k for k, v in r["kept"].items()
                 if v < next(s.quota for s in strata if s.label == k)]
        if "error" not in r and not short:
            done.append(r["outlet"])
        status = (f"ERROR {r['error']}" if "error" in r else f"{r.get('attempts', 0)} attempts") + \
                 (f"; short in {len(short)} {unit}(s): {', '.join(short[:4])}" if short else "")
        lines.append(f"  {r['outlet']:<11} {got:>5}/{r['target']}  ({status})")
    complete = full_period and len(done) == len(keys)
    db.finish_run(run_id, "\n".join(lines), done_outlets=done if full_period else (),
                  complete=complete)
    log(f"finished run {run_id}\n" + "\n".join(lines))
    return {"run_id": run_id, "done": done}


# 主程式：依模式（試跑或逐月）執行收集，必要時在每個月後上傳到雲端。
def main(argv=None) -> int:
    # Windows consoles default to a legacy code page; never crash on a rare character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = parse_args(argv)

    rclone = None
    if a.upload:
        rclone = find_rclone(a.rclone)
        check_remote(rclone, a.upload)
        log(f"off-site storage: {a.upload} (via {rclone})")

    ua = f"NewsBiasDetection/0.1 (academic media-language research; contact: {a.contact})"
    client = PoliteClient(ua, delay=a.delay)
    os.makedirs(os.path.dirname(a.db) or ".", exist_ok=True)
    db = DB(a.db)

    if not a.month:   # pilot mode: daily strata over --start..--end
        strata = daily_strata(a.start, a.end, a.per_day)
        run_window(a, client, db, a.keys, a.start, a.end, strata, None, "day", a.per_day, False)
        if rclone:
            upload_after_month(rclone, a.upload, a.html_dir if a.html == "files" else None, a.db, log)
        log(f"{client.request_count} HTTP requests. Next: python tools/news_collection/report.py --db {a.db}")
        return 0

    for y, m in a.months:   # dataset mode: one month at a time, weekly strata
        label = f"{y}-{m:02d}"
        try:
            start, end = month_bounds(y, m, a.today)
        except ValueError as e:
            log(f"{label}: skipped ({e})")
            continue
        full_month = (end + timedelta(days=1)).day == 1
        strata = weekly_strata(start, end, a.per_week)
        target = sum(s.quota for s in strata)
        # "Done" is re-checked against the current rules, using the sample of the run that
        # completed the outlet (the one the report uses). If it now contains articles the rules
        # exclude (e.g. PTS's Taigi stories) the outlet is topped up instead of skipped; the
        # top-up can reuse valid articles from any earlier run of the month.
        done = {} if a.redo else {k: r for k, r in db.done_outlets(label).items()
                                  if len(valid_prior(db, label, k, strata, r)) >= target}
        keys = [k for k in a.keys if k not in done]
        if not keys:
            log(f"{label}: already complete for all outlets, skipping (use --redo to collect again)")
            continue
        if done:
            log(f"{label}: already complete for {', '.join(sorted(done))}; collecting {', '.join(keys)}")
        if not full_month:
            log(f"{label}: month not over yet, collecting up to {end}; run it again next month")
        run_window(a, client, db, keys, start, end, strata, label, "week", a.per_week, full_month)
        if rclone:
            upload_after_month(rclone, a.upload, a.html_dir if a.html == "files" else None, a.db, log)

    log(f"all done; {client.request_count} HTTP requests. "
        f"Next: python tools/news_collection/report.py --db {a.db} --month {a.month}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Pilot collector: a stratified random sample of one week of news from Taiwanese outlets.

Example:
    python collect.py --contact you@example.com
    python collect.py --contact you@example.com --start 2026-09-24 --end 2026-09-30 --per-day 15
    python collect.py --contact you@example.com --outlets pts,cna --per-day 3   # quick smoke test
"""
from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

from twnews.collector import OutletCollector
from twnews.db import DB
from twnews.extract import TPE
from twnews.http import PoliteClient
from twnews.outlets import OUTLETS

_print_lock = threading.Lock()


# 在終端機印出帶時間戳記的訊息（多執行緒時加鎖避免輸出混在一起）。
def log(msg: str) -> None:
    with _print_lock:
        print(f"{datetime.now(TPE):%H:%M:%S} {msg}", flush=True)


# 主程式：讀取命令列參數，為每家媒體建立收集器並平行執行，最後印出摘要。
def main(argv=None) -> int:
    # Windows consoles default to a legacy code page; never crash on a rare character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    today = datetime.now(TPE).date()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--contact", required=True,
                   help="email or URL put in the User-Agent so site operators can reach you")
    p.add_argument("--start", type=date.fromisoformat, default=today - timedelta(days=7),
                   help="first day (Taipei time), default: 7 days ago")
    p.add_argument("--end", type=date.fromisoformat, default=today - timedelta(days=1),
                   help="last day (inclusive), default: yesterday")
    p.add_argument("--per-day", type=int, default=15, help="articles per outlet per day (default 15)")
    enabled = [k for k, v in OUTLETS.items() if v.get("enabled", True)]
    p.add_argument("--outlets", default=",".join(enabled),
                   help=f"comma-separated subset of: {','.join(OUTLETS)} "
                        f"(default: {','.join(enabled)})")
    p.add_argument("--db", default="pilot.sqlite", help="SQLite file (default pilot.sqlite)")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between requests to one host")
    p.add_argument("--attempt-factor", type=int, default=6,
                   help="give up on an outlet after per_day*days*factor sample attempts")
    p.add_argument("--seed", type=int, default=None, help="random seed for a reproducible sample")
    a = p.parse_args(argv)

    keys = [k.strip() for k in a.outlets.split(",") if k.strip()]
    unknown = [k for k in keys if k not in OUTLETS]
    if unknown:
        p.error(f"unknown outlets: {unknown}")
    if a.end < a.start:
        p.error("--end is before --start")

    ua = f"NewsBiasDetection/0.1 (academic media-language research; contact: {a.contact})"
    client = PoliteClient(ua, delay=a.delay)
    db = DB(a.db)
    run_id = datetime.now(TPE).strftime("%Y%m%d-%H%M%S")
    db.start_run(run_id, a.start.isoformat(), a.end.isoformat(), a.per_day, keys)
    seed = a.seed if a.seed is not None else int(run_id.replace("-", ""))
    log(f"run {run_id}: {a.start}..{a.end}, {a.per_day}/day, outlets={keys}, seed={seed}")

    collectors = [OutletCollector(k, OUTLETS[k], client, db, run_id, a.start, a.end, a.per_day,
                                  a.attempt_factor, seed=seed + i, log=log)
                  for i, k in enumerate(keys)]
    # One thread per outlet: outlets are different hosts, so they can run in parallel
    # while each host still sees at most one request every --delay seconds.
    with ThreadPoolExecutor(max_workers=len(collectors)) as ex:
        results = list(ex.map(lambda c: c.run(), collectors))

    target = a.per_day * ((a.end - a.start).days + 1)
    lines = []
    for r in results:
        got = sum(r["kept"].values())
        status = f"ERROR {r['error']}" if "error" in r else f"{r.get('attempts', 0)} attempts"
        lines.append(f"  {r['outlet']:<11} {got:>4}/{target}  ({status})")
    db.finish_run(run_id, "\n".join(lines))
    log(f"finished run {run_id}; {client.request_count} HTTP requests\n" + "\n".join(lines))
    log(f"next: python report.py --db {a.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

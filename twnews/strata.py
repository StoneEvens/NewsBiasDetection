"""Sampling strata (the time slices each outlet's sample is spread over) and month ranges.

Pilot runs use one stratum per day ("15 articles per day"). Dataset runs collect one calendar
month at a time and use one stratum per week ("100 articles per week"); weeks run Monday to
Sunday and are clipped at the month's edges, with the quota scaled to the days in the clip.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta


# 一個抽樣層（例如某一天或某一週）：標籤、起訖日期與目標篇數。
@dataclass(frozen=True)
class Stratum:
    label: str
    start: date
    end: date      # inclusive
    quota: int

    # 回傳這個抽樣層包含的每一天（ISO 日期字串）。
    def days(self) -> list[str]:
        return [(self.start + timedelta(d)).isoformat() for d in range((self.end - self.start).days + 1)]


# 每天一層：時間範圍內的每一天都抽 per_day 篇（試跑用）。
def daily_strata(start: date, end: date, per_day: int) -> list[Stratum]:
    return [Stratum(d.isoformat(), d, d, per_day)
            for d in (start + timedelta(i) for i in range((end - start).days + 1))]


# 每週一層：週一到週日，在範圍邊緣截斷，目標篇數依截斷後的天數按比例調整。
def weekly_strata(start: date, end: date, per_week: int) -> list[Stratum]:
    out = []
    d = start
    while d <= end:
        week_end = min(end, d + timedelta(days=6 - d.weekday()))   # next Sunday, or the range end
        n_days = (week_end - d).days + 1
        quota = max(1, round(per_week * n_days / 7))
        out.append(Stratum(f"{d:%m-%d}~{week_end:%m-%d}", d, week_end, quota))
        d = week_end + timedelta(days=1)
    return out


# 依執行的設定重建它的抽樣層（報告程式用）。
def strata_for_run(start: date, end: date, unit: str | None, quota: int) -> list[Stratum]:
    return weekly_strata(start, end, quota) if unit == "week" else daily_strata(start, end, quota)


_MONTH = re.compile(r"(\d{4})-(\d{2})")


# 解析月份參數：「2026-03」或「2026-01..2026-09」，回傳依序排列的 (年, 月) 清單。
def parse_months(spec: str) -> list[tuple[int, int]]:
    parts = spec.split("..")
    if len(parts) not in (1, 2) or not all(_MONTH.fullmatch(p.strip()) for p in parts):
        raise ValueError(f"expected YYYY-MM or YYYY-MM..YYYY-MM, got {spec!r}")
    (y0, m0), (y1, m1) = [tuple(int(x) for x in _MONTH.fullmatch(p.strip()).groups())
                          for p in (parts[0], parts[-1])]
    if not (1 <= m0 <= 12 and 1 <= m1 <= 12) or (y1, m1) < (y0, m0):
        raise ValueError(f"bad month range {spec!r}")
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# 回傳某個月份的第一天與最後一天；本月只算到昨天，尚未開始的月份會報錯。
def month_bounds(year: int, month: int, today: date) -> tuple[date, date]:
    first = date(year, month, 1)
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = min(nxt - timedelta(days=1), today - timedelta(days=1))
    if last < first:
        raise ValueError(f"{year}-{month:02d} has no complete days yet")
    return first, last

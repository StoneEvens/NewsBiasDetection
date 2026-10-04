"""Per-outlet discovery and stratified sampling.

For every outlet the goal is the same: `per_day` randomly chosen articles for each day of the
window. Each fetched page is checked for its real publish date, so a candidate URL that turns
out to be outside the window (or not an article) is simply skipped.
"""
from __future__ import annotations

import json
import random
import re
from datetime import date, datetime, timedelta
from typing import Callable, Iterator, Optional
from urllib.parse import urlsplit

from .db import DB
from .extract import TPE, chinese_share, cjk_ratio, extract, parse_datetime
from .http import PoliteClient
from .outlets import CNA_CATEGORIES, LTN_HOSTS, LTN_SECTIONS

MIN_TEXT_CHARS = 50      # shorter bodies are stored but never count toward the sample
MIN_CJK_RATIO = 0.5      # share of Chinese among Chinese+Latin letters below this: not Chinese
PROBE_NEIGHBOURS = 25    # how many nearby IDs to try (each direction) when an ID is missing
PROBE_SAMPLES = 3        # dated articles per probe; their median date is used (robust to outliers)

# Titles of "soft 404" pages: the site answers 200 OK but shows an error page. Liberty Times'
# finance site does this ("網址錯誤 - 自由財經", with a fake 2020-09-28 date); its health site
# shows an untitled "Oops! Sorry, the page not found. 很抱歉！頁面被移除或者是不存在。" page.
SOFT_404 = re.compile(r"網址錯誤|找不到(?:此|該|這個)?(?:頁面|網頁|文章|新聞)|頁面不存在|網頁不存在|"
                      r"文章不存在|查無(?:此|資料)|404 Not Found|Page Not Found|頁面已移除|頁面被移除",
                      re.I)
SOFT_404_MAX_BODY = 200  # only short bodies are checked, so real news *about* a missing page is safe


# 判斷是否為「假的 404」錯誤頁（網站回傳 200 但內容是錯誤訊息）：檢查標題，以及很短的內文。
def is_soft_404(title: Optional[str], text: Optional[str] = None) -> bool:
    if title and SOFT_404.search(title):
        return True
    return bool(text) and len(text) < SOFT_404_MAX_BODY and bool(SOFT_404.search(text))


# 判斷文章是否為中文：先看網頁宣告的語言，再要求內文的字母中至少一半是中文字。
def is_chinese(lang: Optional[str], text: Optional[str]) -> bool:
    """Mandarin-Chinese article? Uses the declared page language when there is one, and always
    requires a mostly-Chinese body (PTS, for example, also publishes Indonesian, Thai,
    Vietnamese, English and Taigi news under the same article-ID sequence; Liberty Times
    reposts English Taipei Times stories). Digits and punctuation are ignored, so number-heavy
    finance and sports stories are not mistaken for foreign-language pages."""
    if lang and not lang.startswith("zh"):
        return False
    return chinese_share(text or "") >= MIN_CJK_RATIO


# 判斷文章能否列入樣本：需有標題、內文夠長，且為中文。
def usable(n_chars, title, lang, text) -> bool:
    return (n_chars or 0) >= MIN_TEXT_CHARS and bool(title) and is_chinese(lang, text)


# 負責單一媒體的文章探索與分層隨機抽樣。
class OutletCollector:
    # 設定媒體、時間範圍與每日目標篇數，並初始化每天已抽到的篇數等狀態。
    def __init__(self, key: str, cfg: dict, client: PoliteClient, db: DB, run_id: str,
                 start: date, end: date, per_day: int, attempt_factor: int = 6,
                 seed: Optional[int] = None, log: Callable[[str], None] = print):
        self.key, self.cfg, self.client, self.db = key, cfg, client, db
        self.run_id, self.start, self.end, self.per_day = run_id, start, end, per_day
        self.days = [start + timedelta(d) for d in range((end - start).days + 1)]
        # Outlets where most guessed URLs don't exist (e.g. China Times) get a bigger budget.
        attempt_factor = cfg.get("attempt_factor", attempt_factor)
        self.budget = per_day * len(self.days) * attempt_factor
        # One or more URL templates for an article ID (Liberty Times needs several, see outlets.py).
        self.templates = list(cfg.get("article_urls") or [cfg.get("article_url")])
        self.template_hits: dict[str, int] = {t: 0 for t in self.templates}
        self.rng = random.Random(seed)
        self._log = log
        self.kept: dict[str, int] = {d.isoformat(): 0 for d in self.days}
        self.seen_final: set[str] = set()
        self.attempts = 0
        self.id_dates: dict[int, datetime] = {}   # ID -> publish time, learned while probing

    # 印出帶有媒體代號前綴的進度訊息。
    def log(self, msg: str) -> None:
        self._log(f"[{self.key}] {msg}")

    # ------------------------------------------------------------------ fetching
    # 下載並解析一篇文章後存進資料庫；已抓過或已知不存在的網址則直接使用快取。
    def fetch_article(self, url: str, purpose: str) -> Optional[dict]:
        """Fetch + extract + store. Returns {'url','final_url','pub','day','ok_text'} or None."""
        c = self.db.get_article(url)
        if c is not None:  # already fetched (e.g. as a probe, or in an earlier run)
            if is_soft_404(c["title"], c["text"]):
                return None
            if self.cfg.get("section_from_url") and c["final_url"]:
                sec = self.section_from_url(c["final_url"], url)
                if sec and sec != c["section"]:
                    self.db.update_section(url, sec)  # relabel pages stored by older versions
            pub = parse_datetime(c["published_at"]) if c["published_at"] else None
            return {"url": url, "final_url": c["final_url"], "pub": pub, "day": c["pub_day"],
                    "ok_text": usable(c["n_chars"], c["title"], c["lang"], c["text"])}
        if self.db.known_missing(url):
            return None
        resp = self.client.get(url)
        if not resp.ok:
            self.db.log(self.run_id, self.key, url, purpose, resp.status, resp.error, "miss")
            return None
        rec = extract(resp.text, resp.url)
        if is_soft_404(rec.get("title"), rec.get("text")):
            # Log it as a 404 so later runs never request this URL again.
            self.db.log(self.run_id, self.key, url, purpose, 404, "soft404", "miss")
            return None
        text = rec.get("text") or ""
        if rec.get("section") is None or self.cfg.get("section_from_url"):
            rec["section"] = self.section_from_url(resp.url, url) or rec.get("section")
        pub = parse_datetime(rec["published_at"]) if rec.get("published_at") else None
        day = pub.date().isoformat() if pub else None
        self.db.save_article({
            "url": url, "final_url": resp.url, "outlet": self.key, "run_id": self.run_id,
            "published_at": rec.get("published_at"), "pub_day": day,
            "title": rec.get("title"), "section": rec.get("section"), "author": rec.get("author"),
            "text": text, "n_chars": len(text), "cjk_ratio": cjk_ratio(text),
            "lang": rec.get("lang"),
            "date_source": rec.get("date_source"), "http_status": resp.status,
        }, resp.text)
        chinese = is_chinese(rec.get("lang"), text)
        self.db.log(self.run_id, self.key, url, purpose, resp.status, None,
                    "no_text" if not text else ("article" if chinese else "non_chinese"))
        return {"url": url, "final_url": resp.url, "pub": pub, "day": day,
                "ok_text": usable(len(text), rec.get("title"), rec.get("lang"), text)}

    # 依文章 ID 嘗試各個網址樣板，回傳第一個存在的網址與其抓取結果（常成功的樣板優先嘗試）。
    def fetch_id(self, i: int, purpose: str) -> tuple[Optional[str], Optional[dict]]:
        """Resolve an article ID to a page. With several templates (Liberty Times), try them in
        order of past success; most IDs resolve on the first or second try."""
        order = sorted(self.templates, key=lambda t: -self.template_hits[t])
        for t in order:
            url = t.format(id=i)
            res = self.fetch_article(url, purpose)
            if res is not None:
                self.template_hits[t] += 1
                return url, res
        return None, None

    # 當網頁本身沒有標示分類時，嘗試從網址推斷分類（如中央社代碼、自由時報路徑）。
    def section_from_url(self, final_url: str, requested: str) -> Optional[str]:
        path = urlsplit(final_url).path.strip("/").split("/")
        host = urlsplit(final_url).netloc
        if self.key == "cna" and len(path) >= 2 and path[1] in CNA_CATEGORIES:
            return CNA_CATEGORIES[path[1]]
        if self.key == "ltn":
            sub = host.split(".")[0]
            if sub in LTN_HOSTS:
                return LTN_HOSTS[sub]
            if len(path) >= 2:
                if path[1][:1].isupper():  # city-level local news, e.g. /news/Taipei/...
                    return "地方"
                return LTN_SECTIONS.get(path[1], path[1])
        if self.key == "ettoday":
            sub = host.split(".")[0]
            return {"star": "娛樂", "sports": "運動", "health": "健康", "travel": "旅遊"}.get(sub)
        return None

    # ------------------------------------------------------------------ sampling
    # 檢查是否每一天都已抽滿目標篇數。
    def _full(self) -> bool:
        return all(v >= self.per_day for v in self.kept.values())

    # 抓取一個候選網址，若它確實在某個尚未抽滿的日子發布且符合條件，就列入樣本。
    def consider(self, url: str, hint_day: Optional[str] = None) -> None:
        """Fetch a candidate and keep it in the sample if it fits a day that still needs articles."""
        if hint_day is not None and self.kept.get(hint_day, self.per_day) >= self.per_day:
            return
        self.attempts += 1
        self._accept(url, self.fetch_article(url, "sample"))

    # 依文章 ID 抓取候選文章（會嘗試各網址樣板），符合條件就列入樣本。
    def consider_id(self, i: int, hint_day: Optional[str] = None) -> None:
        if hint_day is not None and self.kept.get(hint_day, self.per_day) >= self.per_day:
            return
        self.attempts += 1
        url, res = self.fetch_id(i, "sample")
        if url:
            self._accept(url, res)

    # 檢查抓到的文章是否在某個尚未抽滿的日子發布、內容可用且不重複，是的話列入樣本。
    def _accept(self, url: str, res: Optional[dict]) -> None:
        if not res or not res["ok_text"] or res["day"] not in self.kept:
            return
        if self.kept[res["day"]] >= self.per_day or res["final_url"] in self.seen_final:
            return
        self.seen_final.add(res["final_url"])
        self.db.mark_sampled(self.run_id, self.key, url, res["day"])
        self.kept[res["day"]] += 1

    # 依序嘗試候選網址，直到每天都抽滿或用完嘗試次數上限。
    def run_candidates(self, candidates: Iterator[tuple], fn: Optional[Callable] = None) -> None:
        fn = fn or self.consider
        for item, hint in candidates:
            if self._full() or self.attempts >= self.budget:
                if not self._full():
                    self.log(f"attempt budget ({self.budget}) used up before every day was full")
                break
            fn(item, hint)
            if self.attempts % 25 == 0:
                self.log(f"{self.attempts} tried, kept {sum(self.kept.values())}/"
                         f"{self.per_day * len(self.days)}")

    # 依媒體設定的方式（流水號、日期序號或列表 API）執行收集，出錯時不影響其他媒體。
    def run(self) -> dict:
        method = self.cfg["method"]
        try:
            if method == "seq_id":
                self.run_seq_id()
            elif method == "date_seq":
                self.run_date_seq()
            elif method == "ltn_list":
                self.run_ltn_list()
            elif method == "sitemap_list":
                self.run_sitemap_list()
            else:
                raise ValueError(method)
        except Exception as e:  # keep other outlets running
            self.log(f"ERROR {type(e).__name__}: {e}")
            return {"outlet": self.key, "error": f"{type(e).__name__}: {e}", "kept": self.kept}
        self.log(f"done: kept {sum(self.kept.values())} after {self.attempts} attempts; per day {self.kept}")
        return {"outlet": self.key, "kept": self.kept, "attempts": self.attempts}

    # ------------------------------------------------------------------ seq_id
    # 把時間範圍的起訖日期轉成台北時間的起點與終點（終點為最後一天的隔天 0 點）。
    def window_bounds_dt(self) -> tuple[datetime, datetime]:
        lo = datetime(self.start.year, self.start.month, self.start.day, tzinfo=TPE)
        hi = datetime(self.end.year, self.end.month, self.end.day, tzinfo=TPE) + timedelta(days=1)
        return lo, hi

    # 從媒體的 sitemap 讀取目前最新的文章 ID，作為搜尋的起點。
    def anchor_max_id(self) -> int:
        rx = re.compile(self.cfg["id_regex"])
        best = 0
        queue = list(self.cfg["anchor_sitemaps"])
        followed = 0
        while queue:
            sm = queue.pop(0)
            r = self.client.get(sm)
            self.db.log(self.run_id, self.key, sm, "anchor", r.status, r.error, None)
            if not r.ok:
                continue
            if "<sitemapindex" in r.text[:500] and followed < 3:
                # A sitemap *index* lists other sitemaps (UDN does this): read its first children.
                kids = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", r.text)[:3 - followed]
                followed += len(kids)
                queue = kids + queue
                continue
            ids = [int(x) for x in rx.findall(r.text)]
            best = max([best] + ids)
        if not best:
            raise RuntimeError("could not read a recent article ID from the anchor sitemaps")
        return best

    # 取得某個 ID 附近幾篇文章的發布時間中位數；用中位數可避免延後發布的文章誤導搜尋。
    def probe(self, i: int) -> tuple[Optional[int], Optional[datetime]]:
        """Median publish time of the PROBE_SAMPLES existing articles nearest to ID `i`
        (checking i, i-1, i+1, i-2, i+2, ...). One article is not enough: IDs are assigned when
        a story is created, so a delayed story (UDN 9790233 was published two days after
        9790231) can mislead a binary search by a whole day. Any language counts here."""
        found: list[datetime] = []
        for k in range(PROBE_NEIGHBOURS + 1):
            for j in ((i,) if k == 0 else (i - k, i + k)):
                _, res = self.fetch_id(j, "probe")
                if res and res["pub"]:
                    found.append(res["pub"])
                    if len(found) >= PROBE_SAMPLES:
                        break
            if len(found) >= PROBE_SAMPLES:
                break
        if not found:
            return None, None
        med = sorted(found)[len(found) // 2]
        self.id_dates[i] = med
        return i, med

    # 用二分搜尋找出第一篇在指定時間之後發布的文章 ID。
    def first_id_at_or_after(self, t: datetime, lo: int, hi: int) -> int:
        """Smallest ID whose article is published at/after `t`, assuming date(lo) < t <= date(hi)."""
        while hi - lo > 1:
            mid = (lo + hi) // 2
            _, pub = self.probe(mid)
            if pub is None:
                # A long run of missing IDs. Guessing a side could silently cut days out of the
                # window (the bug behind PTS missing 9/27-9/28 in the first pilot), so fail loudly.
                raise RuntimeError(f"no article found within {PROBE_NEIGHBOURS} IDs of {mid}")
            if pub < t:
                lo = mid
            else:
                hi = mid
        return hi

    # 流水號方式：先找出時間範圍對應的 ID 區間，再在區間內隨機抽樣。
    def run_seq_id(self) -> None:
        t_lo, t_hi = self.window_bounds_dt()
        top = self.anchor_max_id()
        _, top_pub = self.probe(top)
        self.log(f"newest ID {top} published {top_pub}")
        if top_pub is None:
            raise RuntimeError("could not read the publish time of the newest article")
        # The newest ID should be from (nearly) now. If it isn't, the anchor sitemap is stale
        # (ETtoday's news-sitemap.xml was stuck in July 2026) and the window would come out empty.
        now = datetime.now(TPE)
        if top_pub < min(t_hi, now) - timedelta(hours=12):
            raise RuntimeError(f"anchor looks stale: newest ID {top} was published {top_pub:%Y-%m-%d %H:%M}; "
                               "update anchor_sitemaps in outlets.py")
        # Walk back until we are before the window start.
        span = self.cfg.get("ids_per_day_guess", 1000) * (len(self.days) + 2)
        lo = top - span
        for _ in range(8):
            _, pub = self.probe(lo)
            if pub is not None and pub < t_lo:
                break
            span *= 2
            lo = top - span
        else:
            raise RuntimeError("could not find an article older than the window start")
        first = self.first_id_at_or_after(t_lo, lo, top)
        last = top if top_pub < t_hi else self.first_id_at_or_after(t_hi, first, top) - 1
        # Widen the range a little: probe medians are approximate, and every candidate's real
        # date is checked anyway (IDs predicted to fall outside the window are skipped for free).
        margin = max(20, (last - first) // 50)
        first, last = max(lo, first - margin), min(top, last + margin)
        self.log(f"window ID range {first}..{last} ({last - first + 1} IDs)")
        ids = list(range(first, last + 1))
        self.rng.shuffle(ids)
        self.run_candidates(((i, self.predict_day(i)) for i in ids), fn=self.consider_id)

    # 根據已探測過的 ID 與日期推估某個 ID 的發布日，用來略過已抽滿日子的 ID。
    def predict_day(self, i: int) -> Optional[str]:
        """Guess an ID's publish day by interpolating between probed IDs, so IDs that almost
        certainly fall in an already-full day are skipped without a request. Returns None
        (= must fetch) when the guess is within 2 hours of midnight or can't be made."""
        known = sorted(self.id_dates.items())
        below = [(k, t) for k, t in known if k <= i]
        above = [(k, t) for k, t in known if k >= i]
        if not below or not above:
            return None
        (k0, t0), (k1, t1) = below[-1], above[0]
        est = t0 if k1 == k0 else t0 + (t1 - t0) * ((i - k0) / (k1 - k0))
        if est.hour < 2 or est.hour >= 22:
            return None
        return est.date().isoformat()

    # ------------------------------------------------------------------ date_seq
    # 日期＋序號方式：為每一天隨機打亂序號後輪流嘗試，讓各天平均抽滿。
    def run_date_seq(self) -> None:
        pools = {}
        for d in self.days:
            seqs = [s for a, b in self.cfg["seq_ranges"] for s in range(a, b + 1)]
            self.rng.shuffle(seqs)
            pools[d.isoformat()] = iter(seqs)

        # 輪流從各天的序號池產生候選網址，已抽滿的日子就不再產生。
        def gen():
            active = list(pools)
            while active:  # round-robin across days so each day fills evenly
                for day in list(active):
                    s = next(pools[day], None)
                    if s is None or self.kept[day] >= self.per_day:
                        active.remove(day)
                        continue
                    yield self.cfg["article_url"].format(date=day.replace("-", ""), seq=s), day
        self.run_candidates(gen())

    # ------------------------------------------------------------------ sitemap_list
    # 讀取時間範圍涵蓋的每月 sitemap，取出文章網址與時間（中天新聞網用）。
    def month_sitemap_entries(self) -> list[tuple[str, Optional[datetime]]]:
        months = sorted({(d.year, d.month) for d in self.days + [self.end + timedelta(days=3)]})
        out = []
        for y, m in months:
            url = self.cfg["month_sitemap"].format(year=y, month=m)
            r = self.client.get(url)
            self.db.log(self.run_id, self.key, url, "list", r.status, r.error, None)
            if not r.ok:
                self.log(f"monthly sitemap {y}-{m:02d} not available (HTTP {r.status})")
                continue
            for block in re.findall(r"<url>(.*?)</url>", r.text, flags=re.S):
                loc = re.search(r"<loc>\s*([^<\s]+)\s*</loc>", block)
                mod = re.search(r"<lastmod>\s*([^<\s]+)\s*</lastmod>", block)
                if loc:
                    out.append((loc[1], parse_datetime(mod[1]) if mod else None))
        return out

    # 中天方式：從每月 sitemap 的完整文章清單中，依日期分組後隨機抽樣。
    def run_sitemap_list(self) -> None:
        start_s, end_s = self.start.isoformat(), self.end.isoformat()
        late_s = (self.end + timedelta(days=3)).isoformat()
        by_day: dict[Optional[str], list[str]] = {}
        entries = self.month_sitemap_entries()
        for url, mod in entries:
            day = mod.date().isoformat() if mod else None
            if day is not None and start_s <= day <= end_s:
                by_day.setdefault(day, []).append(url)
            elif day is None or end_s < day <= late_s:
                # Edited after the window ends (lastmod moves forward) or undated: it may still
                # have been *published* inside the window, so try these after the dated ones.
                by_day.setdefault(None, []).append(url)
        self.log(f"{len(entries)} sitemap entries, "
                 f"{sum(len(v) for k, v in by_day.items() if k)} dated inside the window")
        for v in by_day.values():
            self.rng.shuffle(v)

        # 輪流從各天的網址清單產生候選網址，最後再嘗試日期不明或之後才修改過的網址。
        def gen():
            queues = {k: iter(v) for k, v in by_day.items() if k is not None}
            while queues:
                for day in list(queues):
                    u = next(queues[day], None)
                    if u is None or self.kept.get(day, self.per_day) >= self.per_day:
                        queues.pop(day)
                        continue
                    yield u, day
            for u in by_day.get(None, []):
                yield u, None
        self.run_candidates(gen())

    # ------------------------------------------------------------------ ltn_list
    # 解析自由時報列表 API 的 JSON，取出文章網址，並從圖片路徑推測日期。
    @staticmethod
    def parse_ltn_page(text: str) -> list[dict]:
        try:
            data = json.loads(text).get("data", [])
        except (ValueError, AttributeError):
            return []
        items = list(data.values()) if isinstance(data, dict) else list(data or [])
        out = []
        for it in items:
            if not isinstance(it, dict) or not it.get("url"):
                continue
            hint = None
            m = re.search(r"/(20\d\d)/(\d\d)/(\d\d)/", it.get("photo_S") or it.get("photo_L") or "")
            if m:
                hint = f"{m[1]}-{m[2]}-{m[3]}"
            out.append({"url": it["url"], "hint": hint, "section": it.get("type_en")})
        return out

    # 自由時報方式：逐頁讀取各分類的列表，收集時間範圍內的網址後依日期抽樣。
    def run_ltn_list(self) -> None:
        start_s, end_s = self.start.isoformat(), self.end.isoformat()
        by_day: dict[Optional[str], list[str]] = {}
        for sec in self.cfg["sections"]:
            stale_pages = 0
            n_sec = 0
            for page in range(1, self.cfg["max_pages"] + 1):
                url = self.cfg["list_url"].format(section=sec, page=page)
                r = self.client.get(url)
                self.db.log(self.run_id, self.key, url, "list", r.status, r.error, None)
                items = self.parse_ltn_page(r.text) if r.ok else []
                if not items:
                    break
                hints = [it["hint"] for it in items if it["hint"]]
                for it in items:
                    h = it["hint"]
                    if h is None or start_s <= h <= end_s:
                        by_day.setdefault(h if h and start_s <= h <= end_s else None, []).append(it["url"])
                        n_sec += 1
                stale_pages = stale_pages + 1 if hints and max(hints) < start_s else 0
                if stale_pages >= 3:
                    break
            self.log(f"list {sec}: {n_sec} candidate URLs")
        for v in by_day.values():
            self.rng.shuffle(v)

        # 輪流從各天的網址清單產生候選網址，最後再嘗試無法判斷日期的網址。
        def gen():
            queues = {k: iter(v) for k, v in by_day.items() if k is not None}
            while queues:
                for day in list(queues):
                    u = next(queues[day], None)
                    if u is None or self.kept.get(day, self.per_day) >= self.per_day:
                        queues.pop(day)
                        continue
                    yield u, day
            for u in by_day.get(None, []):   # undated leftovers last
                yield u, None
        self.run_candidates(gen())

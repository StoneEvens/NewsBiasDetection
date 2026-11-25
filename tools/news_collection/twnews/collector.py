"""Per-outlet discovery and stratified sampling.

For every outlet the goal is the same: a fixed number of randomly chosen articles for each
stratum of the window (each day in pilot runs, each week in monthly dataset runs; see strata.py).
Each fetched page is checked for its real publish date, so a candidate URL that turns
out to be outside the window (or not an article) is simply skipped.
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Callable, Iterator, Optional
from urllib.parse import urlsplit

from .db import DB
from .extract import TPE, chinese_share, cjk_ratio, extract, parse_datetime
from .http import PoliteClient
from .outlets import CNA_CATEGORIES, LTN_HOSTS, LTN_SECTIONS
from .strata import Stratum, daily_strata

MIN_TEXT_CHARS = 50      # shorter bodies are stored but never count toward the sample
MIN_CJK_RATIO = 0.5      # share of Chinese among Chinese+Latin letters below this: not Chinese
PROBE_NEIGHBOURS = 25    # how many nearby IDs to try (each direction) when an ID is missing
PROBE_SAMPLES = 3        # dated articles per probe; their median date is used (robust to outliers)
JUMP_CLUSTER = 10        # consecutive IDs checked at each jump stop (stops at the first article)
GAP_CHECKS = 8           # spot checks spread across a suspected empty stretch before believing it
GAP_MIN = 2000           # empty ID stretches at least this long are left out of sampling
ERROR_STREAK = 15        # this many site errors in a row means the site is refusing/failing us
SITE_PAUSES = (300, 900, 1800)   # seconds to pause before resuming after site trouble
HEALTH_EVERY = 15        # outlets using an error status for "missing": re-check a known page this often


# 網站持續回傳錯誤（被拒絕、伺服器錯誤、連線中斷）時拋出，與「文章不存在」區分開來。
class SiteTrouble(RuntimeError):
    """The site keeps answering with errors (403/429/5xx/timeouts), as opposed to 404s."""


# 把一次請求的結果歸類：找到文章、文章不存在（404/410/假404），或網站錯誤。
def classify_status(status: int) -> str:
    return "missing" if status in (404, 410) else "error"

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


# PTS marks its Taiwanese (Taigi) stories with a note such as "（新聞標題、導言為台語文）" or
# "(這條新聞標題、內容是台文)". They are written in Chinese characters and declared zh-hant, so the
# character check above can't tell them from Mandarin.
TAIGI_NOTE = re.compile(r"[（(][^（()）]{0,25}(?:台|臺)(?:語)?文[^（()）]{0,8}[）)]")
# Words common in written Taigi but rare in Mandarin news; only used as a backup signal for
# stories without a section, where PTS's Taigi stories end up (the note is missing on ~1 in 20).
TAIGI_WORDS = re.compile(r"佇|毋|袂|佮|攏|咧|恁|囡仔|查埔|查某|翁仔某|𤆬|揣|佳哉|煞|捌")
TAIGI_WORDS_PER_1000 = 2.0
# Stricter markers that also apply to stories *with* a section: PTS's 2021 Taigi stories carry a
# section (環境, 政治 ...) and no note. These are Taigi function words / morphemes that Mandarin
# news practically never uses; look-aheads drop Mandarin compounds (毋庸, 咱們, 攏絡, 賦予人民).
# Mandarin quotes occasionally contain one or two of them (嘛 in 幹嘛, 攏 + 嘛 in a column), so
# the rule needs several *different* markers. Tuned on the 2021-01/02 samples of all outlets:
# no non-PTS article had more than 2 distinct markers, nor 2 at a density of 2.5 per 1000 chars.
TAIGI_MARKERS = re.compile(
    r"佇|袂|佮|毋(?!庸|寧)|咱(?!們)|穢|湠|遐|嘛|攏(?!絡)|个|囝|啥物|按呢|這馬|今仔日|佳哉|查某|"
    r"查埔|囡仔|𤆬|恁|猶閣|閣再|無法度|真濟|誠濟|足濟|予人(?!民)|代誌|食食|昨昏|暗時|毋過")
TAIGI_MIN_DISTINCT = 3
TAIGI_PAIR_PER_1000 = 2.5


# 判斷文章是否為台語文（以漢字書寫的台語新聞，例如公視台語新聞），這類文章不列入華語樣本。
def is_taigi(text: Optional[str], section: Optional[str] = None) -> bool:
    text = text or ""
    if TAIGI_NOTE.search(text):
        return True
    markers = TAIGI_MARKERS.findall(text)
    distinct = len(set(markers))
    if distinct >= TAIGI_MIN_DISTINCT or (
            distinct == 2 and 1000 * len(markers) / max(1, len(text)) >= TAIGI_PAIR_PER_1000):
        return True
    if section:
        return False
    return 1000 * len(TAIGI_WORDS.findall(text)) / max(1, len(text)) >= TAIGI_WORDS_PER_1000


# 判斷文章能否列入樣本：需有標題、內文夠長，且為華語（不是外語，也不是台語文）。
def usable(n_chars, title, lang, text, section=None) -> bool:
    return ((n_chars or 0) >= MIN_TEXT_CHARS and bool(title) and is_chinese(lang, text)
            and not is_taigi(text, section))


# 負責單一媒體的文章探索與分層隨機抽樣。
class OutletCollector:
    # 設定媒體、時間範圍與各抽樣層（每天或每週）的目標篇數，並初始化已抽到的篇數等狀態。
    def __init__(self, key: str, cfg: dict, client: PoliteClient, db: DB, run_id: str,
                 start: date, end: date, per_day: int, attempt_factor: int = 6,
                 seed: Optional[int] = None, log: Callable[[str], None] = print,
                 strata: Optional[list[Stratum]] = None):
        self.key, self.cfg, self.client, self.db = key, cfg, client, db
        self.run_id, self.start, self.end, self.per_day = run_id, start, end, per_day
        self.days = [start + timedelta(d) for d in range((end - start).days + 1)]
        # Strata: one per day unless given (monthly runs pass one per week).
        self.strata = strata or daily_strata(start, end, per_day)
        self.quota = {s.label: s.quota for s in self.strata}
        self.day_stratum = {d: s.label for s in self.strata for d in s.days()}
        self.target = sum(self.quota.values())
        # Outlets where most guessed URLs don't exist (e.g. China Times) get a bigger budget.
        attempt_factor = cfg.get("attempt_factor", attempt_factor)
        self.budget = self.target * attempt_factor
        # One or more URL templates for an article ID (Liberty Times needs several, see outlets.py).
        self.templates = list(cfg.get("article_urls") or [cfg.get("article_url")])
        self.template_hits: dict[str, int] = {t: 0 for t in self.templates}
        self.rng = random.Random(seed)
        self._log = log
        self.kept: dict[str, int] = {s.label: 0 for s in self.strata}
        self.seen_final: set[str] = set()
        self.attempts = 0
        self.id_dates: dict[int, datetime] = {}   # ID -> publish time, learned while probing
        self.gaps: list[tuple[int, int]] = db.gaps(key)   # unused ID stretches (from earlier runs too)
        self.last_kind = "missing"                # outcome of the latest fetch: found/missing/error
        self.err_streak = 0                       # site errors in a row
        self.err_seen: Counter = Counter()        # status/error -> count, within the streak
        # Statuses that mean "no article here" (SETN also uses 500); non-standard ones get a
        # health check so a real outage isn't mistaken for missing articles.
        self.missing_statuses = tuple(cfg.get("missing_statuses", (404, 410)))
        self.odd_missing = tuple(s for s in self.missing_statuses if s not in (404, 410))
        self.odd_streak = 0
        self.last_ok_url: Optional[str] = None

    # 印出帶有媒體代號前綴的進度訊息。
    def log(self, msg: str) -> None:
        self._log(f"[{self.key}] {msg}")

    # ------------------------------------------------------------------ fetching
    # 記錄一次抓取的結果類型；連續太多次網站錯誤時拋出 SiteTrouble。
    def _note(self, kind: str, detail: str = "") -> None:
        self.last_kind = kind
        if kind != "error":
            self.err_streak = 0
            self.err_seen.clear()
            return
        self.err_streak += 1
        self.err_seen[detail] += 1
        if self.err_streak >= ERROR_STREAK:
            summary = ", ".join(f"{k} ×{n}" for k, n in self.err_seen.most_common(3))
            raise SiteTrouble(f"{self.err_streak} requests in a row failed ({summary})")

    # 下載並解析一篇文章後存進資料庫；已抓過或已知不存在的網址則直接使用快取。
    def fetch_article(self, url: str, purpose: str) -> Optional[dict]:
        """Fetch + extract + store. Returns {'url','final_url','pub','day','ok_text'} or None.
        Afterwards `self.last_kind` says whether a miss was a real 'missing' or a site 'error'."""
        c = self.db.get_article(url)
        if c is not None:  # already fetched (e.g. as a probe, or in an earlier run)
            if is_soft_404(c["title"], c["text"]):
                self._note("missing")
                return None
            self._note("found")
            if self.cfg.get("section_from_url") and c["final_url"]:
                sec = self.section_from_url(c["final_url"], url)
                if sec and sec != c["section"]:
                    self.db.update_section(url, sec)  # relabel pages stored by older versions
            pub = parse_datetime(c["published_at"]) if c["published_at"] else None
            return {"url": url, "final_url": c["final_url"], "pub": pub, "day": c["pub_day"],
                    "ok_text": usable(c["n_chars"], c["title"], c["lang"], c["text"], c["section"])}
        if self.db.known_missing(url):
            self._note("missing")
            return None
        resp = self.client.get(url, no_retry=self.odd_missing) if self.odd_missing else self.client.get(url)
        if not resp.ok:
            if resp.status in self.odd_missing:
                # e.g. SETN's 500 for a non-existent article: logged so it is never re-requested
                self.db.log(self.run_id, self.key, url, purpose, resp.status, "missing", "miss")
                self._note("missing")
                self.odd_streak += 1
                if self.odd_streak % HEALTH_EVERY == 0:
                    self._health_check()
                return None
            kind = classify_status(resp.status)
            self.db.log(self.run_id, self.key, url, purpose, resp.status, resp.error,
                        "miss" if kind == "missing" else "error")
            self._note(kind, resp.error or f"HTTP {resp.status}")
            return None
        self.odd_streak = 0
        self.last_ok_url = resp.url
        rec = extract(resp.text, resp.url)
        if is_soft_404(rec.get("title"), rec.get("text")):
            # Log it as a 404 so later runs never request this URL again.
            self.db.log(self.run_id, self.key, url, purpose, 404, "soft404", "miss")
            self._note("missing")
            return None
        self._note("found")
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
        chinese = is_chinese(rec.get("lang"), text) and not is_taigi(text, rec.get("section"))
        self.db.log(self.run_id, self.key, url, purpose, resp.status, None,
                    "no_text" if not text else ("article" if chinese else "non_chinese"))
        return {"url": url, "final_url": resp.url, "pub": pub, "day": day,
                "ok_text": usable(len(text), rec.get("title"), rec.get("lang"), text, rec.get("section"))}

    # 連續多次收到「代表文章不存在」的非標準狀態碼（例如三立的 500）時，重新請求一篇確定存在的
    # 頁面：能正常開啟就表示只是空號；也失敗的話代表網站真的出問題，拋出 SiteTrouble。
    def _health_check(self) -> None:
        url = self.last_ok_url or (self.cfg.get("anchor_sitemaps") or [None])[0]
        if not url:
            return
        r = self.client.get(url, no_retry=self.odd_missing)
        self.db.log(self.run_id, self.key, url, "health", r.status, r.error, None)
        if not r.ok:
            raise SiteTrouble(f"{self.odd_streak} '{self.odd_missing}' answers in a row and a known "
                              f"page also fails ({r.error or r.status})")

    # 依文章 ID 嘗試各個網址樣板，回傳第一個存在的網址與其抓取結果（常成功的樣板優先嘗試）。
    def fetch_id(self, i: int, purpose: str) -> tuple[Optional[str], Optional[dict]]:
        """Resolve an article ID to a page. With several templates (Liberty Times), try them in
        order of past success; most IDs resolve on the first or second try."""
        order = sorted(self.templates, key=lambda t: -self.template_hits[t])
        any_error = False
        for t in order:
            url = t.format(id=i)
            res = self.fetch_article(url, purpose)
            if res is not None:
                self.template_hits[t] += 1
                return url, res
            any_error |= self.last_kind == "error"
        # Missing only if every template said "not found"; one site error makes it unknown.
        self.last_kind = "error" if any_error else "missing"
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
    # 把之前執行中仍然有效的樣本帶進這次執行，只需要補抽不足的部分；回傳帶入的篇數。
    def preload(self, samples: list[dict]) -> int:
        n = 0
        for smp in samples:
            label = self.day_stratum.get(smp["pub_day"])
            if label is None or self.kept[label] >= self.quota[label] or smp["final_url"] in self.seen_final:
                continue
            self.seen_final.add(smp["final_url"])
            self.db.mark_sampled(self.run_id, self.key, smp["url"], smp["pub_day"])
            self.kept[label] += 1
            n += 1
        return n

    # 檢查是否每個抽樣層都已抽滿目標篇數。
    def _full(self) -> bool:
        return all(self.kept[k] >= q for k, q in self.quota.items())

    # 檢查某一天所屬的抽樣層是否已抽滿（不在時間範圍內的日子視為已滿）。
    def _day_full(self, day: Optional[str]) -> bool:
        label = self.day_stratum.get(day)
        return label is None or self.kept[label] >= self.quota[label]

    # 抓取一個候選網址，若它確實在某個尚未抽滿的抽樣層發布且符合條件，就列入樣本。
    def consider(self, url: str, hint_day: Optional[str] = None) -> None:
        """Fetch a candidate and keep it in the sample if it fits a stratum that still needs articles."""
        if hint_day is not None and self._day_full(hint_day):
            return
        self.attempts += 1
        self._accept(url, self.fetch_article(url, "sample"))

    # 依文章 ID 抓取候選文章（會嘗試各網址樣板），符合條件就列入樣本。
    def consider_id(self, i: int, hint_day: Optional[str] = None) -> None:
        if hint_day is not None and self._day_full(hint_day):
            return
        self.attempts += 1
        url, res = self.fetch_id(i, "sample")
        if url:
            self._accept(url, res)

    # 檢查抓到的文章是否在某個尚未抽滿的抽樣層發布、內容可用且不重複，是的話列入樣本。
    def _accept(self, url: str, res: Optional[dict]) -> None:
        if not res or not res["ok_text"] or self._day_full(res["day"]):
            return
        if res["final_url"] in self.seen_final:
            return
        self.seen_final.add(res["final_url"])
        self.db.mark_sampled(self.run_id, self.key, url, res["day"])
        self.kept[self.day_stratum[res["day"]]] += 1

    # 依序嘗試候選網址，直到每個抽樣層都抽滿或用完嘗試次數上限。
    def run_candidates(self, candidates: Iterator[tuple], fn: Optional[Callable] = None) -> None:
        fn = fn or self.consider
        for item, hint in candidates:
            if self._full() or self.attempts >= self.budget:
                if not self._full():
                    self.log(f"attempt budget ({self.budget}) used up before every "
                             f"{'day' if len(self.strata) == len(self.days) else 'week'} was full")
                break
            fn(item, hint)
            if self.attempts % 25 == 0:
                self.log(f"{self.attempts} tried, kept {sum(self.kept.values())}/{self.target}")

    # 依媒體設定的方式（流水號、日期序號或列表 API）執行收集；網站持續出錯時暫停後接續，
    # 其他錯誤則只結束這家媒體，不影響其他媒體。
    def run(self) -> dict:
        method = {"seq_id": self.run_seq_id, "date_seq": self.run_date_seq,
                  "ltn_list": self.run_ltn_list, "sitemap_list": self.run_sitemap_list}.get(
                      self.cfg["method"])
        try:
            if method is None:
                raise ValueError(self.cfg["method"])
            for pause in list(SITE_PAUSES) + [None]:
                if self._full():   # e.g. a top-up whose earlier articles already fill every quota
                    break
                try:
                    method()   # resumes where it stopped: kept articles and the cache persist
                    break
                except SiteTrouble as e:
                    if pause is None:
                        raise SiteTrouble(f"site still failing after {len(SITE_PAUSES)} pauses: {e}")
                    self.log(f"site trouble: {e}; pausing {pause // 60} min, then resuming")
                    time.sleep(pause)
                    self.err_streak = 0
                    self.err_seen.clear()
        except Exception as e:  # keep other outlets running
            self.log(f"ERROR {type(e).__name__}: {e}")
            return {"outlet": self.key, "error": f"{type(e).__name__}: {e}", "kept": self.kept,
                    "target": self.target}
        self.log(f"done: kept {sum(self.kept.values())}/{self.target} after {self.attempts} attempts; "
                 f"{self.kept}")
        return {"outlet": self.key, "kept": self.kept, "attempts": self.attempts,
                "target": self.target}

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
        site_errors = []
        while queue:
            sm = queue.pop(0)
            r = self.client.get(sm)
            self.db.log(self.run_id, self.key, sm, "anchor", r.status, r.error, None)
            if not r.ok:
                if classify_status(r.status) == "error":
                    site_errors.append(r.error or f"HTTP {r.status}")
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
            if site_errors:   # the site is failing, not the sitemap format: pause and retry
                raise SiteTrouble(f"sitemaps unavailable ({', '.join(site_errors)})")
            raise RuntimeError("could not read a recent article ID from the anchor sitemaps")
        return best

    # 檢查一小段 ID，回傳找到的（ID, 發布時間）清單；若沒找到且超過一半是網站錯誤，
    # 代表「看不清楚」而不是「沒有文章」，此時拋出 SiteTrouble。
    def _scan(self, ids, want: int, where: str) -> list[tuple[int, datetime]]:
        found, errors, checked = [], 0, 0
        for j in ids:
            _, res = self.fetch_id(j, "probe")
            checked += 1
            if res and res["pub"]:
                found.append((j, res["pub"]))
                if len(found) >= want:
                    break
            elif self.last_kind == "error":
                errors += 1
        if not found and errors * 2 > checked:
            raise SiteTrouble(f"{errors} of {checked} requests failed with site errors {where}")
        return found

    # 找出離 ID `i` 最近、實際存在的文章，回傳（代表 ID, 發布時間中位數）；
    # 範圍 (lo, hi) 內完全沒有文章時回傳 (None, None)。
    def probe(self, i: int, lo: Optional[int] = None, hi: Optional[int] = None,
              direction: Optional[int] = None) -> tuple[Optional[int], Optional[datetime]]:
        """Median publish time of a few existing articles nearest to ID `i`.

        1. Scan i, i-1, i+1, ... i±PROBE_NEIGHBOURS. Several articles, not one: IDs are
           assigned when a story is created, so a delayed story (UDN 9790233 was published two
           days after 9790231) could mislead a binary search by a whole day.
        2. If that stretch is empty, jump outward: ±50, ±100, ±200 ..., checking JUMP_CLUSTER
           consecutive IDs at each stop, then narrow down to the edge of the empty stretch.
           This crosses large unused blocks of IDs (TVBS's numbering jumps by ~800,000 in 2026).
        The returned ID is where articles were found, which may be far from `i`; the empty
        stretch in between is remembered in `self.gaps`. Only IDs strictly inside (lo, hi)
        are checked; `direction` (-1 or +1) limits the jump search to one side. Site errors
        (403/5xx/timeouts) never count as "empty": if they stop the search from seeing
        anything, SiteTrouble is raised instead."""
        lo = -1 if lo is None else lo
        hi = float("inf") if hi is None else hi
        inside = lambda j: lo < j < hi and j > 0
        for a, b in self.gaps:     # inside a known unused stretch: start from its nearer edge
            if a <= i <= b:
                edges = [e for e in (a - 1, b + 1) if inside(e)]
                if not edges:
                    return None, None
                i = min(edges, key=lambda e: abs(e - i))
                break
        near = [i] + [j for k in range(1, PROBE_NEIGHBOURS + 1) for j in (i - k, i + k)]
        found = self._scan([j for j in near if inside(j)], PROBE_SAMPLES, f"around ID {i}")
        if found:
            return self._probe_result(i, found)

        r_empty, side_found = PROBE_NEIGHBOURS, None
        r = 2 * PROBE_NEIGHBOURS
        open_sides = {direction} if direction else {-1, 1}
        while side_found is None:
            if not open_sides:
                return None, None          # nothing exists between lo and hi
            for sgn in sorted(open_sides):
                c = i + sgn * r
                if not inside(c):
                    # The next jump would leave the range. Doubling can step over a narrow band
                    # of articles, so sweep the rest of this side evenly before giving up on it.
                    open_sides.discard(sgn)
                    edge = (hi - 1) if sgn > 0 else max(lo + 1, 1)
                    hit = self._sweep(i, sgn, r_empty, abs(edge - i), inside)
                    if hit:
                        side_found, (r_empty, r) = sgn, hit
                        break
                    continue
                c = self._skip_known_gap(c, sgn)
                ids = [c + sgn * k for k in range(JUMP_CLUSTER) if inside(c + sgn * k)]
                if ids and self._scan(ids, 1, f"near ID {c}"):
                    side_found, r = sgn, abs(c - i)
                    break
            else:
                r_empty, r = r, r * 2
        # Narrow down to where articles resume, then verify the stretch in between really is
        # empty: with sparse numbering (older TVBS IDs: ~1 in 4 is an article) a cluster can
        # miss by bad luck, and a false "gap" would hide real articles from sampling.
        sgn, r_found = side_found, r
        for _ in range(8):
            while r_found - r_empty > 4 * JUMP_CLUSTER:
                mid = (r_empty + r_found) // 2
                c = i + sgn * mid
                if self._scan([c + sgn * k for k in range(JUMP_CLUSTER)], 1, f"near ID {c}"):
                    r_found = mid
                else:
                    r_empty = mid
            edge_ids = [i + sgn * d for d in range(r_empty, r_found + JUMP_CLUSTER + PROBE_NEIGHBOURS)]
            found = self._scan([j for j in edge_ids if inside(j)], PROBE_SAMPLES, f"near ID {i}")
            if not found:
                return None, None
            x = found[0][0]
            hit = self._spot_check(i, x, sgn)
            if hit is None:
                break                      # verified: nothing between i and x
            r_empty, r_found = hit         # an article inside the "gap": narrow again, closer in
        else:
            return self._probe_result(x, found)   # couldn't verify: use it, but don't remember a gap
        gap = (i - PROBE_NEIGHBOURS, x - 1) if sgn > 0 else (x + 1, i + PROBE_NEIGHBOURS)
        self.db.add_gap(self.key, *gap)
        self.gaps = self.db.gaps(self.key)
        self.log(f"IDs around {i} are unused; nearest articles start at {x} "
                 f"(skipped an empty stretch of ~{gap[1] - gap[0] + 1} IDs)")
        return self._probe_result(x, found)

    # 在某一側剩下未檢查的範圍內平均掃描 16 個點；找到文章時回傳（最後一個空白的距離, 有文章的距離）。
    def _sweep(self, i: int, sgn: int, d_from: int, d_to: int, inside) -> Optional[tuple[int, int]]:
        n = 16
        last_empty = d_from
        for k in range(1, n + 1):
            d = d_from + (d_to - d_from) * k // n
            c = self._skip_known_gap(i + sgn * d, sgn)
            ids = [c + sgn * j for j in range(JUMP_CLUSTER) if inside(c + sgn * j)]
            if not ids:
                ids = [c - sgn * j for j in range(JUMP_CLUSTER) if inside(c - sgn * j)]
            if ids and self._scan(ids, 1, f"near ID {c}"):
                return last_empty, abs(ids[0] - i)
            last_empty = d
        return None

    # 在疑似空白的區段中平均抽查幾個點；找到文章時回傳新的（已確認空白的距離, 有文章的距離），
    # 全部都沒有文章則回傳 None（確認是空白區段）。
    def _spot_check(self, i: int, x: int, sgn: int) -> Optional[tuple[int, int]]:
        span = abs(x - i) - PROBE_NEIGHBOURS
        if span <= 4 * JUMP_CLUSTER:
            return None                    # short stretch: the narrowing already covered it
        last_empty = PROBE_NEIGHBOURS
        for k in range(1, GAP_CHECKS + 1):
            d = PROBE_NEIGHBOURS + span * k // (GAP_CHECKS + 1)
            c = i + sgn * d
            if self._scan([c + sgn * j for j in range(JUMP_CLUSTER)], 1, f"near ID {c}"):
                self.log(f"stretch {min(i, x)}..{max(i, x)} is not empty (articles near {c}); "
                         f"searching closer")
                return last_empty, d
            last_empty = d
        return None

    # 若某個 ID 落在已知的空白區間內，改用該區間在搜尋方向上的另一端（不需發出請求）。
    def _skip_known_gap(self, c: int, sgn: int) -> int:
        for a, b in self.gaps:
            if a <= c <= b:
                return b + 1 if sgn > 0 else a - 1
        return c

    # 取找到的幾篇文章發布時間的中位數，記錄下來並回傳。
    def _probe_result(self, x: int, found: list[tuple[int, datetime]]) -> tuple[int, datetime]:
        med = sorted(p for _, p in found)[len(found) // 2]
        self.id_dates[x] = med
        return x, med

    # 用二分搜尋找出第一篇在指定時間之後發布的文章 ID。
    def first_id_at_or_after(self, t: datetime, lo: int, hi: int) -> int:
        """Smallest ID whose article is published at/after `t`, assuming date(lo) < t <= date(hi).
        When the midpoint falls in unused IDs, the probe reports where articles actually are,
        and that ID becomes the new bound."""
        while hi - lo > 1:
            mid = (lo + hi) // 2
            x, pub = self.probe(mid, lo, hi)
            if x is None:          # no articles at all strictly between lo and hi
                return hi
            if pub < t:
                lo = x
            else:
                hi = x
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
        # Walk back until we are before the window start, doubling the step each time. The
        # walk continues from wherever articles were actually found, so a big unused block of
        # IDs (crossed by the jump search) doesn't stall it.
        step0 = self.cfg.get("ids_per_day_guess", 1000) * (len(self.days) + 2)
        step, cur = step0, top
        for _ in range(40):
            cand = max(1, cur - step)
            x, pub = self.probe(cand, None, top, direction=-1)   # only older articles matter here
            if x is None:      # stepped below the oldest article: look back up towards `cur`
                x, pub = self.probe(cand, None, cur + 1)
            if x is None:
                raise RuntimeError(f"no articles found below ID {top}")
            if pub < t_lo:
                lo = x
                break
            if cand == 1:
                raise RuntimeError("reached ID 1 without finding an article older than the window start")
            if cand - x > step0:       # crossed a block of unused IDs: resume normal steps from there
                cur, step = x, step0
            else:
                cur, step = min(cand, x), step * 2
        else:
            raise RuntimeError("could not find an article older than the window start")
        first = self.first_id_at_or_after(t_lo, lo, top)
        last = top if top_pub < t_hi else self.first_id_at_or_after(t_hi, first, top) - 1
        # Widen the range a little: probe medians are approximate, and every candidate's real
        # date is checked anyway (IDs predicted to fall outside the window are skipped for free).
        margin = max(20, (last - first) // 50)
        first, last = max(lo, first - margin), min(top, last + margin)
        big = [(a, b) for a, b in self.gaps if b - a + 1 >= GAP_MIN and b >= first and a <= last]
        ids = [i for i in range(first, last + 1) if not any(a <= i <= b for a, b in big)]
        self.log(f"window ID range {first}..{last} ({len(ids)} IDs"
                 + (f"; {last - first + 1 - len(ids)} unused IDs in {len(big)} gap(s) left out)"
                    if big else ")"))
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
                    if s is None or self._day_full(day):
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
                    if u is None or self._day_full(day):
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
                    if u is None or self._day_full(day):
                        queues.pop(day)
                        continue
                    yield u, day
            for u in by_day.get(None, []):   # undated leftovers last
                yield u, None
        self.run_candidates(gen())

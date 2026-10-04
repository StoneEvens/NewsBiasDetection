"""Turn an article page into a record: title, publish time, section, author, body text."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import trafilatura
from lxml import html as lxml_html

TPE = timezone(timedelta(hours=8))

# Meta tags that commonly carry the publish time, in priority order.
DATE_META = [
    ("property", "article:published_time"),
    ("name", "article:published_time"),
    ("itemprop", "datePublished"),
    ("name", "pubdate"),
    ("name", "publishdate"),
    ("name", "parsely-pub-date"),
    ("property", "og:published_time"),
    ("name", "date"),
    ("name", "DC.date.issued"),
    ("name", "citation_date"),
]
SECTION_META = [("property", "article:section"), ("name", "section"),
                 ("itemprop", "articleSection"), ("name", "category")]

_DT_RE = re.compile(
    r"(?P<y>20\d\d)\s*[-/.年]\s*(?P<m>\d{1,2})\s*[-/.月]\s*(?P<d>\d{1,2})\s*日?"
    r"(?:[ T　]*(?P<H>\d{1,2})[:：](?P<M>\d{2})(?:[:：](?P<S>\d{2}))?)?"
    r"(?P<tz>Z|[+-]\d{2}:?\d{2})?")
_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_TITLE_SPLIT = re.compile(r"\s*[|｜]\s*|\s+[-–—]\s+")


# 解析台灣網站常見的各種日期時間格式，沒有時區時視為台北時間。
def parse_datetime(s: Any) -> Optional[datetime]:
    """Parse the date formats Taiwanese sites use. Naive times are taken as Taipei time."""
    if not s or not isinstance(s, str):
        return None
    m = _DT_RE.search(s)
    if not m:
        return None
    try:
        dt = datetime(int(m["y"]), int(m["m"]), int(m["d"]),
                      int(m["H"] or 0), int(m["M"] or 0), int(m["S"] or 0))
    except ValueError:
        return None
    tz = m["tz"]
    if tz:
        if tz == "Z":
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            sign = 1 if tz[0] == "+" else -1
            hh, mm = int(tz[1:3]), int(tz[-2:])
            dt = dt.replace(tzinfo=timezone(sign * timedelta(hours=hh, minutes=mm)))
        return dt.astimezone(TPE)
    return dt.replace(tzinfo=TPE)


# 取出網頁中所有 JSON-LD 結構化資料物件（包含巢狀與 @graph 內的物件）。
def _jsonld_objects(doc) -> list[dict]:
    out = []
    for node in doc.xpath('//script[@type="application/ld+json"]/text()'):
        try:
            data = json.loads(node.strip())
        except (ValueError, TypeError):
            continue
        stack = [data]
        while stack:
            x = stack.pop()
            if isinstance(x, list):
                stack.extend(x)
            elif isinstance(x, dict):
                out.append(x)
                if "@graph" in x:
                    stack.append(x["@graph"])
    return out


# 判斷一個 JSON-LD 物件是否代表文章或網頁。
def _is_article(obj: dict) -> bool:
    t = obj.get("@type", "")
    types = t if isinstance(t, list) else [t]
    return any(isinstance(x, str) and ("Article" in x or x == "WebPage") for x in types)


# 依優先順序尋找第一個有值的 meta 標籤，回傳其內容與來源名稱。
def _meta(doc, pairs) -> tuple[Optional[str], Optional[str]]:
    for attr, val in pairs:
        hits = doc.xpath(f'//meta[@{attr}="{val}"]/@content')
        if hits and hits[0].strip():
            return hits[0].strip(), f"meta:{val}"
    return None, None


# 從可能是清單、字典或字串的值中取出第一個有效的字串。
def _first_str(v: Any) -> Optional[str]:
    if isinstance(v, list):
        v = next((x for x in v if x), None)
    if isinstance(v, dict):
        v = v.get("name")
    return v.strip() if isinstance(v, str) and v.strip() else None


# 去掉標題後面的網站名稱或分類（例如「｜三立新聞網」）。
def clean_title(t: Optional[str]) -> Optional[str]:
    if not t:
        return t
    parts = [p for p in _TITLE_SPLIT.split(t.strip()) if p]
    # Drop trailing site / section labels; keep the longest leading chunk.
    return parts[0] if parts and len(parts[0]) >= 6 else t.strip()


# 計算文字中中文字所占的比例。
def cjk_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return round(len(_CJK.findall(text)) / len(chars), 3) if chars else 0.0


# 計算「字母」中中文字的比例（忽略數字與標點），用來判斷文章語言。
def chinese_share(text: str) -> float:
    """CJK characters / all letters (Chinese, Latin, Thai, ...). Digits and punctuation don't
    count, so a stock table or a sports story full of scores still reads as Chinese, while an
    English (Taipei Times), Thai or Indonesian article scores near 0."""
    letters = sum(1 for ch in text if ch.isalpha())
    return round(len(_CJK.findall(text)) / letters, 3) if letters else 0.0


# 從文章網頁擷取標題、發布時間、分類、作者、語言與內文，依可靠程度由高到低嘗試。
def extract(html: str, url: str) -> dict:
    """Return a dict of extracted fields. Missing values are None."""
    rec: dict[str, Any] = {"title": None, "published_at": None, "section": None,
                           "author": None, "text": None, "date_source": None, "lang": None}
    if not html:
        return rec
    try:
        doc = lxml_html.fromstring(html)
    except (ValueError, lxml_html.etree.ParserError):
        return rec

    # Declared page language (<html lang>, og:locale, content-language), lower-cased.
    langs = doc.xpath("/html/@lang") or doc.xpath('//meta[@property="og:locale"]/@content') \
        or doc.xpath('//meta[@http-equiv="content-language"]/@content')
    rec["lang"] = langs[0].strip().lower().replace("_", "-") if langs and langs[0].strip() else None

    # 1) JSON-LD (most reliable when present)
    pub = None
    for obj in _jsonld_objects(doc):
        if not _is_article(obj):
            continue
        if pub is None:
            pub = parse_datetime(obj.get("datePublished"))
            if pub:
                rec["date_source"] = "jsonld"
        rec["title"] = rec["title"] or _first_str(obj.get("headline"))
        rec["section"] = rec["section"] or _first_str(obj.get("articleSection"))
        rec["author"] = rec["author"] or _first_str(obj.get("author"))

    # 2) meta tags
    if pub is None:
        val, src = _meta(doc, DATE_META)
        pub = parse_datetime(val)
        if pub:
            rec["date_source"] = src
    if pub is None:
        times = doc.xpath("//time/@datetime")
        pub = parse_datetime(times[0]) if times else None
        if pub:
            rec["date_source"] = "time_tag"
    if rec["section"] is None:
        rec["section"], _ = _meta(doc, SECTION_META)
    if rec["title"] is None:
        og, _ = _meta(doc, [("property", "og:title")])
        rec["title"] = og

    # 3) body text + fallback metadata via trafilatura
    text = trafilatura.extract(html, url=url, include_comments=False,
                               include_tables=False, favor_precision=True)
    rec["text"] = text
    meta = trafilatura.extract_metadata(html, default_url=url)
    tra_date = None
    if meta is not None:
        rec["title"] = rec["title"] or meta.title
        rec["author"] = rec["author"] or meta.author
        if rec["section"] is None and meta.categories:
            rec["section"] = meta.categories[0]
        tra_date = parse_datetime(meta.date) if meta.date else None

    # 4) no structured date: first "date + time" in the visible text near the top,
    #    accepted only if it agrees with trafilatura's date guess (when there is one).
    if pub is None:
        head_text = " ".join(doc.xpath("//body//text()"))[:4000]
        for m in _DT_RE.finditer(head_text):
            if m["H"]:
                cand = parse_datetime(m.group(0))
                if cand and (tra_date is None or cand.date() == tra_date.date()):
                    pub, rec["date_source"] = cand, "text_regex"
                break
    if pub is None and tra_date is not None:
        pub, rec["date_source"] = tra_date, "trafilatura(date only)"

    rec["title"] = clean_title(rec["title"])
    rec["published_at"] = pub.isoformat() if pub else None
    return rec

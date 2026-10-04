"""Offline tests against simulated news sites (no network needed).

    python -m pytest tests -q
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta

import pytest

from twnews.collector import OutletCollector
from twnews.db import DB
from twnews.extract import TPE, extract, parse_datetime
from twnews.http import Response

BODY = "。".join(["立法院今天針對總預算案進行審查，朝野立委意見分歧"] * 6)


# 產生一個假的新聞網頁 HTML，可指定日期放在 JSON-LD、meta 標籤或內文中。
def page(title, pub_iso=None, mode="jsonld", section="政治", lang="zh-TW", body=None):
    head = ""
    if mode == "jsonld":
        head = ('<script type="application/ld+json">' + json.dumps(
            {"@context": "https://schema.org", "@type": "NewsArticle", "headline": title,
             "datePublished": pub_iso, "articleSection": section,
             "author": {"@type": "Person", "name": "記者王小明"}}, ensure_ascii=False) + "</script>")
    elif mode == "meta":
        head = (f'<meta property="article:published_time" content="{pub_iso}">'
                f'<meta property="og:title" content="{title} | 新聞網">')
    body_date = f"<span>{pub_iso[:10].replace('-', '/')} {pub_iso[11:16]}</span>" if mode == "text" else ""
    return (f"<html><head><title>{title}</title>{head}</head><body><h1>{title}</h1>{body_date}"
            f"<article><p>{body or BODY}</p><p>{body or BODY}</p></article></body></html>"
            ).replace("<html>", f'<html lang="{lang}">' if lang else "<html>")


# 模擬網站的假 HTTP 用戶端，依網址規則回傳預先設定的頁面，不需連網。
class FakeClient:
    """Serves a fake outlet. `articles` maps URL -> (title, publish datetime)."""

    # 記錄網址規則與對應的處理函式，並初始化請求計數。
    def __init__(self, routes):
        self.routes = routes   # list of (regex, handler(match) -> (status, text))
        self.request_count = 0
        self.urls = []

    # 依網址找到對應規則並回傳模擬的回應；沒有規則符合時回傳 404。
    def get(self, url):
        self.request_count += 1
        self.urls.append(url)
        for rx, handler in self.routes:
            m = re.fullmatch(rx, url)
            if m:
                status, text = handler(m)
                return Response(url, status, text)
        return Response(url, 404, "")


T0 = datetime(2026, 9, 1, 0, 0, tzinfo=TPE)
START, END = date(2026, 9, 24), date(2026, 9, 30)


# 建立一個採流水號 ID 的模擬網站（每 7 個 ID 缺一篇），並回傳用戶端與相關資訊。
def seq_site():
    """IDs 100000..: one article every 6 minutes from T0; every 7th ID missing."""
    # 依文章 ID 計算其發布時間（每篇間隔 6 分鐘）。
    def pub(i):
        return T0 + timedelta(minutes=6 * (i - 100000))
    max_id = 100000 + int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)

    # 回傳指定 ID 的文章頁面；被設定為缺漏的 ID 則回傳 404。
    def article(m):
        i = int(m[1])
        if i % 7 == 0 or i < 100000 or i > max_id:
            return 404, ""
        return 200, page(f"新聞標題第{i}號報導", pub(i).isoformat())

    # 回傳列出最新文章網址的模擬 sitemap。
    def sitemap(m):
        urls = "".join(f"<url><loc>https://x.tw/news/{i}</loc></url>" for i in range(max_id - 50, max_id + 1))
        return 200, f"<urlset>{urls}</urlset>"
    return FakeClient([(r"https://x\.tw/news/(\d+)", article),
                       (r"https://x\.tw/sitemap\.xml", sitemap)]), pub, max_id


SEQ_CFG = dict(method="seq_id", article_url="https://x.tw/news/{id}",
               anchor_sitemaps=["https://x.tw/sitemap.xml"], id_regex=r"x\.tw/news/(\d+)",
               ids_per_day_guess=200)


# 測試各種台灣網站常見的日期格式都能正確解析並轉成台北時間。
def test_parse_datetime_formats():
    assert parse_datetime("2026-09-25T19:30:00+08:00").hour == 19
    assert parse_datetime("2026-09-25T11:30:00Z").hour == 19          # converted to Taipei
    assert parse_datetime("2026/09/25 19:30").minute == 30
    assert parse_datetime("2026年09月25日 23:23").hour == 23
    assert parse_datetime("2026-9-5").day == 5
    assert parse_datetime("nonsense") is None


@pytest.mark.parametrize("mode,src", [("jsonld", "jsonld"),
                                      ("meta", "meta:article:published_time"),
                                      ("text", "text_regex")])
# 測試從 JSON-LD、meta 標籤與內文三種來源都能正確擷取發布時間與標題。
def test_extract_modes(mode, src):
    rec = extract(page("沈伯洋批市府四年無作為", "2026-09-25T19:30:00+08:00", mode), "https://x.tw/a")
    assert rec["published_at"].startswith("2026-09-25T19:30")
    assert rec["date_source"] == src
    assert rec["title"] == "沈伯洋批市府四年無作為"
    assert rec["text"] and len(rec["text"]) > 100


# 測試流水號 ID 的抽樣方式能讓每一天都抽滿指定篇數，且都落在時間範圍內。
def test_seq_id_sampling(tmp_path):
    client, pub, max_id = seq_site()
    db = DB(str(tmp_path / "t.sqlite"))
    c = OutletCollector("fake", SEQ_CFG, client, db, "r1", START, END, per_day=5, seed=1,
                        log=lambda m: None)
    res = c.run()
    assert "error" not in res, res
    assert all(v == 5 for v in res["kept"].values()), res["kept"]
    rows = db.conn.execute("SELECT a.pub_day, a.url FROM samples s JOIN articles a USING(url)").fetchall()
    assert len(rows) == 35 and all("2026-09-24" <= d <= "2026-09-30" for d, _ in rows)
    # probes are stored but not in the sample; requests stay modest
    assert client.request_count < 200, client.request_count


# 測試重新執行時會使用資料庫快取，而不是重新下載已抓過的頁面。
def test_rerun_reuses_cache(tmp_path):
    client, *_ = seq_site()
    db = DB(str(tmp_path / "t.sqlite"))
    OutletCollector("fake", SEQ_CFG, client, db, "r1", START, END, 3, seed=2, log=lambda m: None).run()
    n1 = client.request_count
    OutletCollector("fake", SEQ_CFG, client, db, "r2", START, END, 3, seed=2, log=lambda m: None).run()
    assert client.request_count - n1 < n1 / 3   # second run mostly served from the DB


# 測試「日期＋序號」的抽樣方式（如中央社）能讓每一天都抽滿。
def test_date_seq_sampling(tmp_path):
    # 回傳指定日期與序號的模擬中央社文章；部分序號不存在時回傳 404。
    def article(m):
        d, s = m[1], int(m[2])
        if s > 300 or s % 3 == 0:
            return 404, ""
        day = datetime.strptime(d, "%Y%m%d").replace(tzinfo=TPE)
        return 200, page(f"中央社報導{d}-{s}", (day + timedelta(minutes=4 * s)).isoformat(), "meta")
    client = FakeClient([(r"https://c\.tw/news/aall/(\d{8})(\d{4})\.aspx", article)])
    cfg = dict(method="date_seq", article_url="https://c.tw/news/aall/{date}{seq:04d}.aspx",
               seq_ranges=[(1, 450)])
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("cna", cfg, client, db, "r1", START, END, 4, seed=3, log=lambda m: None).run()
    assert all(v == 4 for v in res["kept"].values()), res


# 測試自由時報的列表 API 抽樣方式能讓每一天都抽滿，且能從網址判斷分類。
def test_ltn_list_sampling(tmp_path):
    # list API returns a dict keyed by position, newest first, 20 per page, 3 h apart per item
    newest = datetime(2026, 10, 1, 14, tzinfo=TPE)

    # 產生指定分類與頁碼的模擬列表資料（每頁 20 則，越後面越舊）。
    def items_for(sec, page):
        out = {}
        for k in range(20):
            n = (page - 1) * 20 + k
            t = newest - timedelta(hours=3 * n)
            if t < T0:
                break
            no = 5590000 - n * 10 - len(sec)
            out[str(n)] = {"no": str(no), "url": f"https://n.ltn.tw/news/{sec}/breakingnews/{no}",
                           "time": t.strftime("%H:%M"),
                           "photo_S": f"https://img/Upload/news/250/{t:%Y/%m/%d}/x.jpg"}
        return out
    pubs = {}

    # 回傳模擬的列表 API JSON，並記下每則網址的發布時間供文章頁使用。
    def listing(m):
        d = items_for(m[1], int(m[2]))
        for v in d.values():
            pubs[v["url"]] = newest - timedelta(hours=3 * int(next(k for k, x in d.items() if x is v)))
        return 200, json.dumps({"code": 200, "data": d})

    # 回傳列表中出現過的文章頁面，其餘回傳 404。
    def article(m):
        url = m.group(0)
        if url not in pubs:
            return 404, ""
        return 200, page(f"自由時報報導{m[2]}", pubs[url].isoformat(), "meta")
    client = FakeClient([(r"https://n\.ltn\.tw/ajax/breakingnews/(\w+)/(\d+)", listing),
                         (r"https://n\.ltn\.tw/news/(\w+)/breakingnews/(\d+)", article)])
    cfg = dict(method="ltn_list", list_url="https://n.ltn.tw/ajax/breakingnews/{section}/{page}",
               sections=["politics", "world"], max_pages=20)
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("ltn", cfg, client, db, "r1", START, END, 2, seed=4, log=lambda m: None).run()
    assert all(v == 2 for v in res["kept"].values()), res
    # sections come from the URL when the page lacks one
    secs = {r[0] for r in db.conn.execute("SELECT section FROM articles")}
    assert secs <= {"政治", "國際"}, secs


ID_BODY = ("Taraf upah minimum dinaikkan, tapi faktanya penghasilan upah per jam pekerja migran "
           "lebih tinggi dibandingkan tahun lalu menurut data Kementerian Tenaga Kerja. ") * 3


# 測試非中文文章（例如公視的印尼語新聞）會被跳過，不會進入樣本。
def test_non_chinese_articles_are_not_sampled(tmp_path):
    """PTS-style site: every 4th ID is an Indonesian-language article (declared or not)."""
    # 依文章 ID 計算其發布時間。
    def pub(i):
        return T0 + timedelta(minutes=6 * (i - 100000))
    max_id = 100000 + int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)

    # 回傳文章頁面，其中每 4 個 ID 有 1 篇是印尼語文章。
    def article(m):
        i = int(m[1])
        if i > max_id:
            return 404, ""
        if i % 4 == 0:   # half declare lang="id", half don't: the CJK ratio must catch those
            return 200, page("Taraf upah minimum dinaikkan", pub(i).isoformat(),
                             lang="id" if i % 8 == 0 else None, body=ID_BODY)
        return 200, page(f"新聞標題第{i}號報導", pub(i).isoformat())

    # 回傳列出最新文章網址的模擬 sitemap。
    def sitemap(m):
        return 200, "".join(f"<loc>https://x.tw/news/{i}</loc>" for i in range(max_id - 20, max_id + 1))
    client = FakeClient([(r"https://x\.tw/news/(\d+)", article), (r"https://x\.tw/sitemap\.xml", sitemap)])
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("pts", SEQ_CFG, client, db, "r1", START, END, 4, seed=5, log=lambda m: None).run()
    assert all(v == 4 for v in res["kept"].values()), res
    titles = [r[0] for r in db.conn.execute("SELECT a.title FROM samples JOIN articles a USING(url)")]
    assert titles and all(t.startswith("新聞標題") for t in titles), titles
    assert db.conn.execute("SELECT COUNT(*) FROM fetch_log WHERE outcome='non_chinese'").fetchone()[0] > 0


# 測試 ID 大量缺漏時，不會再把時間範圍開頭的幾天誤切掉（重現公視的錯誤）。
def test_id_gaps_do_not_cut_days_from_window(tmp_path):
    """Reproduces the first pilot's PTS bug: long runs of missing IDs used to push the lower
    bound forward, dropping the first days of the window. Here ~70% of IDs are missing."""
    # 依文章 ID 計算其發布時間。
    def pub(i):
        return T0 + timedelta(minutes=6 * (i - 100000))
    max_id = 100000 + int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)
    rnd = __import__("random").Random(0)
    exists = {i for i in range(100000, max_id + 1) if rnd.random() < 0.3}

    # 只有存在的 ID 回傳文章頁面，其餘回傳 404。
    def article(m):
        i = int(m[1])
        return (200, page(f"新聞標題第{i}號報導", pub(i).isoformat())) if i in exists else (404, "")

    # 回傳列出最新文章網址的模擬 sitemap。
    def sitemap(m):
        return 200, "".join(f"<loc>https://x.tw/news/{i}</loc>" for i in sorted(exists)[-20:])
    client = FakeClient([(r"https://x\.tw/news/(\d+)", article), (r"https://x\.tw/sitemap\.xml", sitemap)])
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("pts", SEQ_CFG, client, db, "r1", START, END, 2, seed=6, log=lambda m: None).run()
    assert "error" not in res, res
    assert all(v == 2 for v in res["kept"].values()), res["kept"]


# 測試自由時報式的多網址樣板：每個 ID 只存在於其中一個樣板，仍能每天抽滿且不會猜錯網址。
def test_multi_template_ids(tmp_path):
    # 依文章 ID 計算其發布時間。
    def pub(i):
        return T0 + timedelta(minutes=6 * (i - 100000))
    max_id = 100000 + int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)
    homes = {0: "politics", 1: "ec", 2: "sports", 3: "local"}   # "local" has no template

    # 只有當網址樣板與該 ID 的真正分類相符時才回傳文章，否則回傳 404。
    def article(m):
        sec, i = m[1], int(m[2])
        if i > max_id or homes[i % 4] != sec:
            return 404, ""
        return 200, page(f"自由時報{sec}報導{i}", pub(i).isoformat())

    # 回傳含有跳脫斜線網址的列表 JSON，用來測試錨點 ID 的讀取。
    def listing(m):
        return 200, json.dumps({"data": [{"url": f"https://x.tw/politics/breakingnews/{max_id}"}]})
    client = FakeClient([(r"https://x\.tw/(\w+)/breakingnews/(\d+)", article),
                         (r"https://x\.tw/ajax/list", listing)])
    cfg = dict(method="seq_id", id_regex=r"breakingnews\\?/(\d+)", ids_per_day_guess=200,
               anchor_sitemaps=["https://x.tw/ajax/list"],
               article_urls=["https://x.tw/politics/breakingnews/{id}",
                             "https://x.tw/ec/breakingnews/{id}",
                             "https://x.tw/sports/breakingnews/{id}"])
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("ltn", cfg, client, db, "r1", START, END, 3, attempt_factor=12, seed=7,
                          log=lambda m: None).run()
    assert "error" not in res, res
    assert all(v == 3 for v in res["kept"].values()), res["kept"]
    urls = [r[0] for r in db.conn.execute("SELECT url FROM samples")]
    assert {u.split("/")[3] for u in urls} <= {"politics", "ec", "sports"}


# 測試錨點是 sitemap 索引（如聯合報）時，會自動讀取子 sitemap 取得最新 ID。
def test_anchor_follows_sitemap_index(tmp_path):
    client, pub, max_id = seq_site()

    # 回傳只列出子 sitemap 的索引檔。
    def index(m):
        return 200, ('<?xml version="1.0"?><sitemapindex><sitemap><loc>https://x.tw/sitemap.xml'
                     '</loc></sitemap></sitemapindex>')
    client.routes.insert(0, (r"https://x\.tw/index\.xml", index))
    cfg = dict(SEQ_CFG, anchor_sitemaps=["https://x.tw/index.xml"])
    c = OutletCollector("udn", cfg, client, DB(str(tmp_path / "t.sqlite")), "r1", START, END, 1,
                        seed=8, log=lambda m: None)
    assert c.anchor_max_id() == max_id


# 測試錨點 sitemap 過期（最新文章早於時間範圍）時會明確報錯，而不是默默抽到 0 篇。
def test_stale_anchor_is_reported(tmp_path):
    client, pub, max_id = seq_site()
    stale_top = 100000 + 200   # published early in September, long before the window

    # 回傳一個只列出很舊文章的過期 sitemap。
    def stale(m):
        return 200, f"<loc>https://x.tw/news/{stale_top}</loc>"
    client.routes.insert(0, (r"https://x\.tw/stale\.xml", stale))
    cfg = dict(SEQ_CFG, anchor_sitemaps=["https://x.tw/stale.xml"])
    res = OutletCollector("ettoday", cfg, client, DB(str(tmp_path / "t.sqlite")), "r1", START, END,
                          2, seed=9, log=lambda m: None).run()
    assert "anchor looks stale" in res.get("error", ""), res


# 測試「假 404」頁（回傳 200 但標題是「網址錯誤」、日期是假的）不會被當成文章，也不會誤導網址樣板順序。
def test_soft_404_template_is_ignored(tmp_path):
    # 依文章 ID 計算其發布時間。
    def pub(i):
        return T0 + timedelta(minutes=6 * (i - 100000))
    max_id = 100000 + int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)

    # 模擬自由財經：任何 ID 都回傳 200 的錯誤頁，日期固定為 2020-09-28。
    def soft(m):
        return 200, page("網址錯誤 - 自由財經", "2020-09-28T00:00:00+08:00")

    # 真正的文章只存在於 politics 樣板。
    def real(m):
        i = int(m[1])
        return (200, page(f"政治新聞{i}", pub(i).isoformat())) if i <= max_id else (404, "")

    # 回傳含有最新 ID 的錨點頁。
    def anchor(m):
        return 200, f"breakingnews/{max_id}"
    client = FakeClient([(r"https://x\.tw/ec/breakingnews/(\d+)", soft),
                         (r"https://x\.tw/politics/breakingnews/(\d+)", real),
                         (r"https://x\.tw/anchor", anchor)])
    cfg = dict(method="seq_id", id_regex=r"breakingnews/(\d+)", ids_per_day_guess=240,
               anchor_sitemaps=["https://x.tw/anchor"],
               article_urls=["https://x.tw/ec/breakingnews/{id}",
                             "https://x.tw/politics/breakingnews/{id}"])
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("ltn", cfg, client, db, "r1", START, END, 3, seed=10,
                          log=lambda m: None).run()
    assert "error" not in res, res
    assert all(v == 3 for v in res["kept"].values()), res["kept"]
    assert all("/politics/" in r[0] for r in db.conn.execute("SELECT url FROM samples"))
    assert db.known_missing("https://x.tw/ec/breakingnews/100500") or \
        not db.has_article("https://x.tw/ec/breakingnews/100500")


# 測試部分文章延後發布（ID 小但日期晚兩天，如聯合報）時，時間範圍的最後一天不會被切掉。
def test_delayed_publish_outliers_do_not_cut_last_day(tmp_path):
    max_id = 100000 + int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)
    for seed in range(8):
        # 每次隨機挑約 1/8 的 ID 延後兩天發布（比真實情況嚴苛，用來檢驗中位數探測）。
        rnd = __import__("random").Random(1000 + seed)
        late = {i for i in range(100000, max_id + 1) if rnd.random() < 1 / 8}

        # 依 ID 計算發布時間，被選中的 ID 延後兩天。
        def pub(i, late=late):
            t = T0 + timedelta(minutes=6 * (i - 100000))
            return t + timedelta(days=2) if i in late else t

        # 回傳文章頁（ID 超過最新值則 404）。
        def article(m, pub=pub):
            i = int(m[1])
            return (200, page(f"聯合報新聞{i}", pub(i).isoformat())) if i <= max_id else (404, "")

        # 回傳列出最新文章的 sitemap。
        def sitemap(m):
            return 200, "".join(f"<loc>https://x.tw/news/{i}</loc>" for i in range(max_id - 20, max_id + 1))
        client = FakeClient([(r"https://x\.tw/news/(\d+)", article),
                             (r"https://x\.tw/sitemap\.xml", sitemap)])
        db = DB(str(tmp_path / f"t{seed}.sqlite"))
        res = OutletCollector("udn", SEQ_CFG, client, db, "r1", START, END, 4, seed=seed,
                              log=lambda m: None).run()
        assert "error" not in res, res
        assert all(v == 4 for v in res["kept"].values()), (seed, res["kept"])


# 測試中天式的每月 sitemap 抽樣：能從完整清單中每天抽滿，且之後才修改過的文章仍可被抽到。
def test_month_sitemap_sampling(tmp_path):
    pubs = {}
    t = datetime(2026, 9, 20, tzinfo=TPE)
    k = 0
    while t < datetime(2026, 10, 3, tzinfo=TPE):
        pubs[f"https://c.tw/news/items/x{k:05d}"] = t
        t += timedelta(minutes=37)
        k += 1
    edited = set(list(pubs)[::5])   # every 5th article was edited 2 days after publishing

    # 回傳指定月份的 sitemap；被修改過的文章 lastmod 會比發布時間晚兩天。
    def month(m):
        y, mo = int(m[1]), int(m[2])
        rows = []
        for u, p in pubs.items():
            mod = p + timedelta(days=2) if u in edited else p
            if (mod.year, mod.month) == (y, mo):
                rows.append(f"<url><loc>{u}</loc><lastmod>{mod.isoformat()}</lastmod></url>")
        return (200, "<urlset>" + "".join(rows) + "</urlset>") if rows else (404, "")

    # 回傳文章頁，發布時間寫在 meta 標籤。
    def article(m):
        u = m.group(0)
        return (200, page(f"中天新聞{u[-5:]}", pubs[u].isoformat(), "meta")) if u in pubs else (404, "")
    client = FakeClient([(r"https://c\.tw/rss/sitemap-articles-(\d{4})-(\d{2})\.xml", month),
                         (r"https://c\.tw/news/items/\w+", article)])
    cfg = dict(method="sitemap_list",
               month_sitemap="https://c.tw/rss/sitemap-articles-{year:04d}-{month:02d}.xml")
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("ctinews", cfg, client, db, "r1", START, END, 6, seed=11,
                          log=lambda m: None).run()
    assert "error" not in res, res
    assert all(v == 6 for v in res["kept"].values()), res["kept"]
    # efficiency: nearly every request should be a kept article (dates come from the sitemap)
    sample_reqs = sum(1 for u in client.urls if "/items/" in u)
    assert sample_reqs <= 6 * 7 * 1.3, sample_reqs


# 測試語言判斷：數字很多的中文財經/體育新聞算中文，英文、泰文、印尼文不算。
def test_language_check_ignores_digits():
    from twnews.collector import is_chinese
    stock = "創意（3443）、華星光（4979）等7檔9/29打入處置，健策（3653）等38檔列注意股，" * 3
    sports = "阿姆斯壯（Pete Crow-Armstrong）季後賽7打數0安打，小熊隊0：3遭教士橫掃。" * 3
    assert is_chinese("zh-tw", stock) and is_chinese("zh-tw", sports)
    assert not is_chinese("zh-tw", "《TAIPEI TIMES》Taiwanese wins e-sports bronze. " * 5)
    assert not is_chinese(None, "วันนี้ พนักงาน ไกวไกว จงลี่ นัดหยุดงาน " * 5)
    assert not is_chinese(None, "Hari ini pekerja migran di Taiwan berkumpul. " * 5)
    assert not is_chinese("id", stock)


# 測試沒有標題、只在內文寫「頁面不存在」的錯誤頁也會被當成假 404；長篇真新聞則不會。
def test_soft_404_detected_from_short_body():
    from twnews.collector import is_soft_404
    assert is_soft_404(None, "Oops!\n        Sorry,the page not found.\n很抱歉！頁面被移除或者是不存在。")
    assert is_soft_404("網址錯誤 - 自由財經", "")
    assert not is_soft_404("政府網站大當機", "民眾反映頁面不存在，" + "數位部說明原因。" * 40)


# 測試自由時報的分類取自最終網址（轉址後的子網站或路徑），而不是頁面自己宣告的分類。
def test_ltn_section_from_final_url(tmp_path):
    from twnews.outlets import OUTLETS
    col = OutletCollector("ltn", OUTLETS["ltn"], None, DB(str(tmp_path / "t.sqlite")), "r1",
                          START, END, 1, log=lambda m: None)
    f = col.section_from_url
    assert f("https://def.ltn.com.tw/article/breakingnews/5587371", "") == "軍武"
    assert f("https://ent.ltn.com.tw/news/breakingnews/5587229", "") == "娛樂"
    assert f("https://news.ltn.com.tw/news/society/breakingnews/5594668", "") == "社會"
    assert f("https://news.ltn.com.tw/news/Taipei/breakingnews/5590000", "") == "地方"

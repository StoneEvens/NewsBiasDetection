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


# ---------------------------------------------------------------- monthly dataset runs
from twnews.strata import month_bounds, parse_months, weekly_strata  # noqa: E402


# 測試每週抽樣層：週一到週日、在月份邊緣截斷，目標篇數依天數按比例分配。
def test_weekly_strata_follow_calendar_weeks():
    st = weekly_strata(date(2026, 1, 1), date(2026, 1, 31), 100)   # Jan 1 2026 is a Thursday
    assert [s.label for s in st] == ["01-01~01-04", "01-05~01-11", "01-12~01-18",
                                     "01-19~01-25", "01-26~01-31"]
    assert [s.quota for s in st] == [57, 100, 100, 100, 86]
    assert sum(len(s.days()) for s in st) == 31


# 測試月份參數的解析（含跨年範圍）與本月只算到昨天。
def test_month_ranges():
    assert parse_months("2026-03") == [(2026, 3)]
    assert parse_months("2025-11..2026-02") == [(2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    for bad in ("2026-3", "2026-05..2026-01", "2026-13"):
        with pytest.raises(ValueError):
            parse_months(bad)
    assert month_bounds(2026, 9, date(2026, 10, 5)) == (date(2026, 9, 1), date(2026, 9, 30))
    assert month_bounds(2026, 10, date(2026, 10, 5)) == (date(2026, 10, 1), date(2026, 10, 4))
    with pytest.raises(ValueError):
        month_bounds(2026, 11, date(2026, 10, 5))


# 測試以「每週」為抽樣層時，每一週都會抽滿（含被截斷的週）。
def test_weekly_sampling_fills_every_week(tmp_path):
    client, _, _ = seq_site()
    db = DB(str(tmp_path / "t.sqlite"))
    start, end = date(2026, 9, 16), date(2026, 9, 30)   # the fake site starts on Sep 1
    st = weekly_strata(start, end, 14)
    res = OutletCollector("fake", SEQ_CFG, client, db, "r1", start, end, per_day=0, seed=12,
                          log=lambda m: None, strata=st).run()
    assert res["kept"] == {s.label: s.quota for s in st}, res
    assert res["target"] == sum(s.quota for s in st) == 10 + 14 + 6   # Wed-Sun, full week, Mon-Wed


# 測試原始 HTML 存到獨立檔案時，主資料庫不再保存 HTML，而獨立檔案有完整內容。
def test_raw_html_in_separate_file(tmp_path):
    import gzip
    import sqlite3
    client, _, _ = seq_site()
    db = DB(str(tmp_path / "main.sqlite"))
    db.set_html_store("files", str(tmp_path / "html" / "2026-09_r1.sqlite"))
    OutletCollector("fake", SEQ_CFG, client, db, "r1", START, END, 2, seed=13, log=lambda m: None).run()
    path = db.close_html_store()
    n_main, n_html_in_main = db.conn.execute(
        "SELECT count(*), count(raw_html_gz) FROM articles").fetchone()
    pages = sqlite3.connect(path).execute("SELECT url, raw_html_gz FROM pages").fetchall()
    assert n_main > 0 and n_html_in_main == 0 and len(pages) == n_main
    assert "<html" in gzip.decompress(pages[0][1]).decode()


# 模擬 rclone 指令（用本機資料夾代替雲端），讓測試在 Windows 與 Linux 都能執行。
def fake_rclone_run(cmd):
    import os
    import shutil
    op, *args = cmd[1:]
    if op == "mkdir":
        os.makedirs(args[0], exist_ok=True)
    elif op == "move":
        os.makedirs(args[1], exist_ok=True)
        for f in os.listdir(args[0]):
            shutil.move(os.path.join(args[0], f), os.path.join(args[1], f))
    elif op == "copyto":
        shutil.copyfile(args[0], args[1])
    else:
        return f"unknown command {op}"
    return None


# 端對端測試逐月模式：收集一整個月、上傳 HTML 與資料庫、重跑時略過已完成的月份，並產生報告。
def test_month_mode_end_to_end(tmp_path, monkeypatch):
    import os
    import collect
    import report
    from twnews.outlets import OUTLETS

    # 依網址中的日期與序號回傳一篇文章（序號超過每天篇數則回傳 404）。
    def article(m):
        day, seq = m[1], int(m[2])
        if seq > 60:
            return 404, ""
        pub = datetime(int(day[:4]), int(day[4:6]), int(day[6:]), 8, tzinfo=TPE) + timedelta(minutes=10 * seq)
        return 200, page(f"每日新聞第{seq}則（{day}）", pub.isoformat())
    client = FakeClient([(r"https://w\.tw/(\d{8})-(\d+)\.html", article)])
    monkeypatch.setitem(OUTLETS, "wire", dict(name="假通訊社", camp="baseline", medium="wire",
                                             method="date_seq", seq_ranges=[(1, 80)],
                                             article_url="https://w.tw/{date}-{seq}.html"))
    monkeypatch.setattr(collect, "PoliteClient", lambda ua, delay: client)
    monkeypatch.setattr(collect, "_today", lambda: date(2026, 10, 5))
    import twnews.upload
    monkeypatch.setattr(twnews.upload, "_run", fake_rclone_run)
    monkeypatch.setattr(collect, "find_rclone", lambda path=None: "rclone")
    monkeypatch.chdir(tmp_path)
    remote = str(tmp_path / "cloud")
    args = ["--contact", "t@example.com", "--outlets", "wire", "--db", "news.sqlite",
            "--month", "2026-09", "--per-week", "7", "--upload", remote]

    assert collect.main(args) == 0
    con = DB("news.sqlite").conn
    (run_id, complete, done), = con.execute("SELECT run_id, complete, done_outlets FROM runs").fetchall()
    assert complete == 1 and done == "wire"
    assert con.execute("SELECT count(*) FROM samples").fetchone()[0] == 30   # 1/day x 30 days
    # raw HTML went to the "cloud", not the main database; the local html/ folder is empty
    assert os.listdir(tmp_path / "data" / "news_collection" / "html") == []
    assert os.listdir(os.path.join(remote, "html")) == [f"2026-09_{run_id}.sqlite"]
    assert os.path.exists(os.path.join(remote, "news.sqlite"))
    assert con.execute("SELECT count(raw_html_gz) FROM articles").fetchone()[0] == 0

    n_requests = client.request_count
    assert collect.main(args) == 0                      # second run: month already complete
    assert client.request_count == n_requests
    assert con.execute("SELECT count(*) FROM runs").fetchone()[0] == 1

    assert report.main(["--db", "news.sqlite", "--month", "2026-09"]) == 0
    text = (tmp_path / "data" / "news_collection" / "exports" / "dataset_report.md").read_text(encoding="utf-8")
    assert "| wire | 30/30 | 30 |" in text and "every stratum reached its target" in text


# 測試上傳失敗時本機檔案會保留，不會遺失資料。
def test_failed_upload_keeps_local_files(tmp_path, monkeypatch):
    import os
    import twnews.upload
    from twnews.upload import upload_after_month
    monkeypatch.setattr(twnews.upload, "_run",
                        lambda cmd: "exit 1: Failed to create file system: token expired")
    (tmp_path / "html").mkdir()
    (tmp_path / "html" / "2026-09_r1.sqlite").write_bytes(b"x" * 10)
    (tmp_path / "news.sqlite").write_bytes(b"y" * 10)
    msgs = []
    ok = upload_after_month("rclone", "gdrive:x", str(tmp_path / "html"),
                            str(tmp_path / "news.sqlite"), msgs.append)
    assert not ok and os.listdir(tmp_path / "html") == ["2026-09_r1.sqlite"]
    assert any("token expired" in m for m in msgs)


# 測試試跑模式（每天一層）仍可正常收集並產生逐日報告。
def test_pilot_mode_report(tmp_path, monkeypatch):
    import collect
    import report
    client, _, _ = seq_site()
    from twnews.outlets import OUTLETS
    monkeypatch.setitem(OUTLETS, "fake", dict(SEQ_CFG, name="假新聞網", camp="baseline", medium="online"))
    monkeypatch.setattr(collect, "PoliteClient", lambda ua, delay: client)
    monkeypatch.chdir(tmp_path)
    assert collect.main(["--contact", "t@example.com", "--outlets", "fake", "--start", "2026-09-24",
                         "--end", "2026-09-30", "--per-day", "2"]) == 0
    assert report.main([]) == 0
    text = (tmp_path / "data" / "news_collection" / "exports" / "pilot_report.md").read_text(encoding="utf-8")
    assert "## Sampled articles per day" in text and "| fake | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 14 |" in text
    assert "every stratum reached its target" in text


# ---------------------------------------------------------------- unused ID blocks / site errors
J_SMALL = datetime(2026, 9, 12, tzinfo=TPE)   # IDs skip 120 numbers here (like SETN at New Year)
J_BIG = datetime(2026, 9, 20, tzinfo=TPE)     # IDs jump by 800,000 here (like TVBS in 2026)


# 建立一個文章編號有跳號的模擬網站：9/12 跳 120 號、9/20 跳 80 萬號。
def gap_site():
    """One article every 6 minutes (an archive going back long before T0); every 7th ID missing;
    two jumps in the numbering."""
    # 依發布順序 k 計算文章 ID（含兩次跳號）。
    def id_of(k):
        t = T0 + timedelta(minutes=6 * k)
        return 100000 + k + (120 if t >= J_SMALL else 0) + (800000 if t >= J_BIG else 0)
    k_small = int((J_SMALL - T0).total_seconds() // 360)
    k_big = int((J_BIG - T0).total_seconds() // 360)
    k_max = int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)
    max_id = id_of(k_max)

    # 由文章 ID 反推發布順序 k（ID 100000 以下是 T0 之前的舊文章）；落在跳號區間的 ID 回傳 None。
    def k_of(i):
        for shift, k0, k1 in ((800120, k_big, k_max), (120, k_small, k_big - 1), (0, -99999, k_small - 1)):
            k = i - 100000 - shift
            if k0 <= k <= k1:
                return k
        return None

    # 回傳指定 ID 的文章；不存在或每第 7 號的 ID 回傳 404。
    def article(m):
        i = int(m[1])
        k = k_of(i)
        if k is None or i % 7 == 0:
            return 404, ""
        return 200, page(f"新聞標題第{i}號報導", (T0 + timedelta(minutes=6 * k)).isoformat())

    # 回傳列出最新文章網址的模擬 sitemap。
    def sitemap(m):
        urls = "".join(f"<url><loc>https://x.tw/news/{i}</loc></url>" for i in range(max_id - 50, max_id + 1))
        return 200, f"<urlset>{urls}</urlset>"
    return FakeClient([(r"https://x\.tw/news/(\d+)", article),
                       (r"https://x\.tw/sitemap\.xml", sitemap)])


# 測試編號大跳號（80 萬）與小跳號（120）時，搜尋仍能找到範圍，且抽樣會略過空白區段。
@pytest.mark.parametrize("start,end", [
    (date(2026, 9, 14), date(2026, 9, 18)),   # between the jumps: walking back must cross the big gap
    (date(2026, 9, 8), date(2026, 9, 14)),    # contains the small gap (25 neighbours are not enough)
    (date(2026, 9, 17), date(2026, 9, 23)),   # contains the big gap: sampling must leave it out
])
def test_unused_id_blocks_are_crossed(tmp_path, start, end):
    client = gap_site()
    db = DB(str(tmp_path / "t.sqlite"))
    logs = []
    res = OutletCollector("tvbs", SEQ_CFG, client, db, "r1", start, end, 3, seed=14,
                          log=logs.append).run()
    assert "error" not in res, (res, logs[-5:])
    assert all(v == 3 for v in res["kept"].values()), res["kept"]
    assert client.request_count < 1500, client.request_count
    # A second run (e.g. the next month) reuses the remembered gaps instead of rediscovering them.
    client2 = gap_site()
    OutletCollector("tvbs", SEQ_CFG, client2, db, "r2", start, end, 3, seed=15, log=lambda m: None).run()
    assert client2.request_count < client.request_count


# 包裝模擬網站：在指定的請求次數區間內回傳網站錯誤（例如 503 或 403）。
class FlakyClient:
    # 設定要在哪些請求次數回傳錯誤，以及錯誤的狀態碼。
    def __init__(self, inner, bad, status=503):
        self.inner, self.bad, self.status = inner, bad, status
        self.request_count = 0

    # 在錯誤區間內回傳網站錯誤，其他時候交給原本的模擬網站處理。
    def get(self, url):
        self.request_count += 1
        if self.request_count in self.bad:
            return Response(url, 0 if self.status == 0 else self.status, "",
                            error="ConnectionError" if self.status == 0 else None)
        return self.inner.get(url)


# 測試網站暫時出錯時會暫停後接續完成，而且不會把錯誤當成「文章不存在」快取起來。
def test_site_trouble_pauses_and_resumes(tmp_path, monkeypatch):
    import twnews.collector as coll
    monkeypatch.setattr(coll, "SITE_PAUSES", (300, 900, 1800))
    client, _, _ = seq_site()
    flaky = FlakyClient(client, bad=range(30, 10 ** 6), status=503)
    pauses = []

    # 模擬暫停：記錄暫停秒數，並讓網站在暫停期間恢復正常（不真的等待）。
    def fake_sleep(sec):
        pauses.append(sec)
        flaky.bad = range(0)
    monkeypatch.setattr(coll.time, "sleep", fake_sleep)
    db = DB(str(tmp_path / "t.sqlite"))
    logs = []
    res = OutletCollector("fake", SEQ_CFG, flaky, db, "r1", START, END, 3, seed=16,
                          log=logs.append).run()
    assert "error" not in res and all(v == 3 for v in res["kept"].values()), (res, logs)
    assert pauses == [300] and any("site trouble" in m for m in logs)
    # failures were logged as site errors, not as 404s (which would never be requested again)
    n_err = db.conn.execute("SELECT count(*) FROM fetch_log WHERE outcome='error'").fetchone()[0]
    assert n_err == coll.ERROR_STREAK
    failed = [u for u, in db.conn.execute("SELECT url FROM fetch_log WHERE outcome='error'")]
    assert not any(db.known_missing(u) for u in failed)


# 測試網站持續拒絕請求時，最後以清楚的錯誤訊息結束這家媒體，而不是「找不到文章」。
def test_site_that_keeps_refusing_is_reported(tmp_path, monkeypatch):
    import twnews.collector as coll
    monkeypatch.setattr(coll, "SITE_PAUSES", (0, 0))
    monkeypatch.setattr(coll.time, "sleep", lambda sec: None)
    client, _, _ = seq_site()
    blocked = FlakyClient(client, bad=range(10, 10 ** 6), status=403)
    res = OutletCollector("fake", SEQ_CFG, blocked, DB(str(tmp_path / "t.sqlite")), "r1",
                          START, END, 3, seed=17, log=lambda m: None).run()
    assert "site still failing after 2 pauses" in res["error"] and "HTTP 403" in res["error"]


# 測試零星的連線中斷不會被誤判為網站故障（例如 TVBS 50 個 404 中夾一次斷線）。
def test_occasional_error_is_not_site_trouble(tmp_path, monkeypatch):
    import twnews.collector as coll
    monkeypatch.setattr(coll, "SITE_PAUSES", ())
    client = gap_site()
    flaky = FlakyClient(client, bad={40, 95, 160, 230}, status=0)
    res = OutletCollector("tvbs", SEQ_CFG, flaky, DB(str(tmp_path / "t.sqlite")), "r1",
                          date(2026, 9, 14), date(2026, 9, 18), 3, seed=18, log=lambda m: None).run()
    assert "error" not in res, res


# 建立一個模擬 TVBS 的網站：舊編號稀疏（每 4 個 ID 才有 1 篇），9/20 起改用從 2,000,000 開始的新編號。
def sparse_then_jump_site():
    jump_k = int((J_BIG - T0).total_seconds() // 360)
    k_max = int((datetime(2026, 10, 1, 15, tzinfo=TPE) - T0).total_seconds() // 360)
    new_base = 2_000_000

    # 依發布順序 k 計算文章 ID：舊編號每篇占 4 個號碼（位置隨 k 變動），新編號連續。
    def id_of(k):
        return 100000 + 4 * k + (k * 7) % 4 if k < jump_k else new_base + (k - jump_k)

    # 由 ID 反推發布順序 k；不是文章的 ID 回傳 None。
    def k_of(i):
        if i >= new_base:
            k = i - new_base + jump_k
            return k if jump_k <= k <= k_max else None
        k = (i - 100000) // 4
        return k if -20000 <= k < jump_k and id_of(k) == i else None

    # 回傳指定 ID 的文章；不是文章的 ID 回傳 404。
    def article(m):
        k = k_of(int(m[1]))
        if k is None:
            return 404, ""
        return 200, page(f"新聞標題第{m[1]}號報導", (T0 + timedelta(minutes=6 * k)).isoformat())

    # 回傳列出最新文章網址的模擬 sitemap。
    def sitemap(m):
        top = id_of(k_max)
        urls = "".join(f"<url><loc>https://x.tw/news/{i}</loc></url>" for i in range(top - 50, top + 1))
        return 200, f"<urlset>{urls}</urlset>"
    return FakeClient([(r"https://x\.tw/news/(\d+)", article),
                       (r"https://x\.tw/sitemap\.xml", sitemap)]), id_of


# 測試稀疏的舊編號不會被誤判為空白區段（TVBS 一月份抽到 0 篇的原因），且舊版存下的錯誤區段會被忽略。
def test_sparse_numbering_is_not_mistaken_for_a_gap(tmp_path):
    import sqlite3
    client, id_of = sparse_then_jump_site()
    path = str(tmp_path / "t.sqlite")
    # A database from the previous version, holding a wrong "gap" that covers the whole window.
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE id_gaps (outlet TEXT NOT NULL, lo INTEGER NOT NULL, hi INTEGER NOT NULL, "
                "found_at TEXT, PRIMARY KEY (outlet, lo, hi))")
    old.execute("INSERT INTO id_gaps VALUES ('tvbs', 100500, 1999000, 'x')")
    old.commit()
    old.close()
    db = DB(path)
    assert db.gaps("tvbs") == []          # unverified rows from the old version are ignored
    logs = []
    res = OutletCollector("tvbs", SEQ_CFG, client, db, "r1", date(2026, 9, 10), date(2026, 9, 16), 3,
                          seed=19, log=logs.append).run()
    assert "error" not in res and all(v == 3 for v in res["kept"].values()), (res, logs[-6:])
    # The remembered gap lies between the old and new numbering, never inside the old one.
    last_old = id_of(int((J_BIG - T0).total_seconds() // 360) - 1)
    for a, b in db.gaps("tvbs"):
        assert a > last_old - 30 and b < 2_000_000, (a, b, last_old)
    assert client.request_count < 1200, client.request_count


# 測試台語文新聞的辨識：公視的台語文註記、沒有分類且用詞明顯是台語的文章；一般華語新聞不受影響。
def test_taigi_stories_are_recognised():
    from twnews.collector import is_taigi, usable
    note1 = "冷氣團+輻射冷卻 新竹關西3.9度平地上寒 受到強烈大陸冷氣團影響，佇新竹關西只有3.9度。(這條新聞標題、內容是台文)"
    note2 = "憲法法庭今年頭个釋憲判決 經過憲法法庭審查，嘛認定違憲。（新聞標題、導言為台語文）"
    no_note = ("中反對臺美關稅協議 咱外交部：中國無權插手 中國外交部表示反對，咱外交部回應，"
               "中國無權插手，毋過臺灣會繼續佮美國合作，攏照規矩來。") * 2
    assert is_taigi(note1, "生活") and is_taigi(note2, None) and is_taigi(no_note, None)
    mandarin = "彰化市寶山路水鹿突衝出 自小客煞車不及撞上，駕駛受到驚嚇，所幸無人受傷。" * 3
    assert not is_taigi(mandarin, "社會")
    feature = "疼惜。穿山甲01》半瞑的生態調查 在台灣穿山甲屬於二級保育類野生動物，一群人長期努力。" * 3
    assert not is_taigi(feature, None)           # no section, but plain Mandarin: kept
    assert not usable(len(note1), "標題", "zh-hant", note1, "生活")
    assert usable(len(mandarin), "標題", "zh-tw", mandarin, "社會")
    # 2021 PTS Taigi stories have a section and no note: caught by distinct Taigi markers.
    sectioned = ("H5N8禽流感穢來歐亞 高雄有渡鳥仔屎驗出病毒 舊年年底禽流感佇歐洲和亞洲開始湠，"
                 "日本和韓國有袂少雞佮鴨，因為感染予人撲殺。") * 2
    assert is_taigi(sectioned, "環境")
    # Mandarin with one or two stray markers (幹嘛, a quoted 攏/嘛) stays Mandarin.
    quote = ("中小學延後開學，家長在群組問：延4天幹嘛、又要延？教育局表示，各校攏會配合。"
             + "相關措施將另行公布，請家長留意學校通知與後續安排，並注意孩童健康狀況。" * 30)
    assert not is_taigi(quote, "生活") and not is_taigi(quote, None)


# 測試補抽：先前樣本中後來被判定無效的文章（例如台語文）會被補上，其餘有效樣本直接沿用，不重新抓取。
@pytest.mark.parametrize("same_second", [False, True])
def test_rerun_tops_up_invalid_samples(tmp_path, monkeypatch, same_second):
    if same_second:   # fast machines start consecutive runs within one second (seen on a Debian server)
        import twnews.db
        monkeypatch.setattr(twnews.db, "now_iso", lambda: "2026-10-05T00:00:00+00:00")
    import collect
    import report
    from twnews.outlets import OUTLETS

    # 依網址中的日期與序號回傳一篇文章（序號超過每天篇數則回傳 404）。
    def article(m):
        day, seq = m[1], int(m[2])
        if seq > 60:
            return 404, ""
        pub = datetime(int(day[:4]), int(day[4:6]), int(day[6:]), 8, tzinfo=TPE) + timedelta(minutes=10 * seq)
        return 200, page(f"每日新聞第{seq}則（{day}）", pub.isoformat())
    client = FakeClient([(r"https://w\.tw/(\d{8})-(\d+)\.html", article)])
    monkeypatch.setitem(OUTLETS, "wire", dict(name="假通訊社", camp="baseline", medium="wire",
                                             method="date_seq", seq_ranges=[(1, 80)],
                                             article_url="https://w.tw/{date}-{seq}.html"))
    monkeypatch.setattr(collect, "PoliteClient", lambda ua, delay: client)
    monkeypatch.setattr(collect, "_today", lambda: date(2026, 10, 5))
    monkeypatch.chdir(tmp_path)
    args = ["--contact", "t@example.com", "--outlets", "wire", "--db", "news.sqlite",
            "--month", "2026-09", "--per-week", "14", "--html", "none"]
    assert collect.main(args) == 0
    con = DB("news.sqlite").conn
    # Pretend 5 sampled articles turned out to be Taigi stories (as PTS's did).
    bad = [u for u, in con.execute("SELECT url FROM samples LIMIT 5")]
    for u in bad:
        con.execute("UPDATE articles SET text = text || '（新聞標題、導言為台語文）' WHERE url=?", (u,))
    con.commit()
    assert report.main(["--db", "news.sqlite", "--month", "2026-09"]) == 0
    assert "5 sampled articles no longer meet" in (tmp_path / "data" / "news_collection" / "exports" / "dataset_report.md").read_text(encoding="utf-8")

    n = client.request_count
    assert collect.main(args) == 0                     # re-run: tops up only the 5
    assert client.request_count - n < 40, client.request_count - n
    assert report.main(["--db", "news.sqlite", "--month", "2026-09"]) == 0
    text = (tmp_path / "data" / "news_collection" / "exports" / "dataset_report.md").read_text(encoding="utf-8")
    assert "| wire | 60/60 | 60 |" in text and "no longer meet" not in text
    latest = con.execute("SELECT run_id FROM runs ORDER BY started_at DESC, rowid DESC LIMIT 1").fetchone()[0]
    sampled = {u for u, in con.execute("SELECT url FROM samples WHERE run_id=?", (latest,))}
    assert not sampled & set(bad) and len(sampled) == 60


# 測試補抽判斷只看「完成該媒體的那次執行」：中斷執行留下的多餘樣本不會讓錯誤的樣本被當成已完成，
# 但可以拿來補位，不必重新抓取。
@pytest.mark.parametrize("same_second", [False, True])
def test_top_up_uses_spare_samples_from_interrupted_run(tmp_path, monkeypatch, same_second):
    if same_second:   # fast machines start consecutive runs within one second (seen on a Debian server)
        import twnews.db
        monkeypatch.setattr(twnews.db, "now_iso", lambda: "2026-10-05T00:00:00+00:00")
    import collect
    from twnews.outlets import OUTLETS

    # 依網址中的日期與序號回傳一篇文章（序號超過每天篇數則回傳 404）。
    def article(m):
        day, seq = m[1], int(m[2])
        if seq > 60:
            return 404, ""
        pub = datetime(int(day[:4]), int(day[4:6]), int(day[6:]), 8, tzinfo=TPE) + timedelta(minutes=10 * seq)
        return 200, page(f"每日新聞第{seq}則（{day}）", pub.isoformat())
    client = FakeClient([(r"https://w\.tw/(\d{8})-(\d+)\.html", article)])
    monkeypatch.setitem(OUTLETS, "wire", dict(name="假通訊社", camp="baseline", medium="wire",
                                             method="date_seq", seq_ranges=[(1, 80)],
                                             article_url="https://w.tw/{date}-{seq}.html"))
    monkeypatch.setattr(collect, "PoliteClient", lambda ua, delay: client)
    monkeypatch.setattr(collect, "_today", lambda: date(2026, 10, 5))
    monkeypatch.chdir(tmp_path)
    args = ["--contact", "t@example.com", "--outlets", "wire", "--db", "news.sqlite",
            "--month", "2026-09", "--per-week", "14", "--html", "none"]
    assert collect.main(args + ["--redo"]) == 0           # plays the interrupted first run
    db = DB("news.sqlite")
    first = db.conn.execute("SELECT run_id FROM runs").fetchone()[0]
    db.conn.execute("UPDATE runs SET finished_at=NULL, done_outlets=NULL, complete=0 WHERE run_id=?", (first,))
    db.conn.commit()
    assert collect.main(args + ["--redo", "--seed", "99"]) == 0   # the run that completed it
    done_run = db.done_outlets("2026-09")["wire"]
    bad = [u for u, in db.conn.execute(
        "SELECT url FROM samples WHERE run_id=? AND url NOT IN (SELECT url FROM samples WHERE run_id=?) LIMIT 3",
        (done_run, first))]
    assert len(bad) == 3
    for u in bad:
        db.conn.execute("UPDATE articles SET text = text || '(這條新聞標題、內容是台文)' WHERE url=?", (u,))
    db.conn.commit()
    n = client.request_count
    assert collect.main(args) == 0
    latest = db.done_outlets("2026-09")["wire"]
    assert latest != done_run                          # not skipped: it was re-checked and topped up
    sampled = {u for u, in db.conn.execute("SELECT url FROM samples WHERE run_id=?", (latest,))}
    assert len(sampled) == 60 and not sampled & set(bad)
    assert client.request_count - n < 5                 # filled from the interrupted run's spares


# 包裝模擬網站：把「文章不存在」的 404 改成 500（三立 2026 年 10 月底起的行為），可選擇從某次請求起整站故障。
class Status500Client:
    # 設定要包裝的模擬網站，以及從第幾次請求開始整站都回傳 500（None 表示不故障）。
    def __init__(self, inner, outage_from=None):
        self.inner, self.outage_from = inner, outage_from
        self.request_count = 0
        self.no_retry_seen = set()

    # 回傳模擬回應：缺號回 500；整站故障時一律回 500。
    def get(self, url, no_retry=()):
        self.request_count += 1
        self.no_retry_seen |= set(no_retry)
        if self.outage_from is not None and self.request_count >= self.outage_from:
            return Response(url, 500, "", error="http_500")
        r = self.inner.get(url)
        if r.status == 404 and "/news/" in url:
            return Response(url, 500, "", error="http_500")
        return r


SETN_CFG = dict(SEQ_CFG, missing_statuses=(404, 410, 500))


# 測試三立用 500 表示缺號時：會當成「文章不存在」處理、不重試，且仍能跨越編號空白區段完成抽樣。
def test_status_500_means_missing_for_setn(tmp_path):
    client = Status500Client(gap_site())
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("setn", SETN_CFG, client, db, "r1", date(2026, 9, 8), date(2026, 9, 14), 3,
                          seed=20, log=lambda m: None).run()
    assert "error" not in res and all(v == 3 for v in res["kept"].values()), res
    assert 500 in client.no_retry_seen                    # no slow retries on these 500s
    # remembered like 404s: a second run does not request those numbers again
    missing = [u for u, in db.conn.execute("SELECT url FROM fetch_log WHERE error='missing' LIMIT 20")]
    assert missing and all(db.known_missing(u) for u in missing)


# 測試三立整站故障（連正常頁面也回 500）時，健康檢查會發現並暫停，而不是把整個範圍當成空號。
def test_real_outage_is_still_detected_when_500_means_missing(tmp_path, monkeypatch):
    import twnews.collector as coll
    monkeypatch.setattr(coll, "SITE_PAUSES", (0,))
    monkeypatch.setattr(coll.time, "sleep", lambda sec: None)
    client = Status500Client(gap_site(), outage_from=40)
    db = DB(str(tmp_path / "t.sqlite"))
    res = OutletCollector("setn", SETN_CFG, client, db, "r1", date(2026, 9, 8), date(2026, 9, 14), 3,
                          seed=21, log=lambda m: None).run()
    assert "site still failing" in res.get("error", ""), res
    assert db.gaps("setn") == []                          # no false "empty stretch" was stored


# 測試 HTTP 層：列在 no_retry 的狀態碼會立刻回傳（只發一次請求），其他 500 仍照常重試。
def test_http_client_no_retry(monkeypatch):
    import twnews.http as h
    calls = []

    # 假的 requests 回應物件。
    class R:
        # 記錄假回應的網址與狀態碼。
        def __init__(self, url, code):
            self.url, self.status_code, self.text, self.headers, self.encoding = url, code, "", {}, "utf-8"
            self.apparent_encoding = "utf-8"

    # 假的 requests 連線：robots.txt 回 404，其他網址一律回 500。
    class S:
        headers = {}

        # 記錄請求並回傳假回應。
        def get(self, url, timeout=None, allow_redirects=True):
            calls.append(url)
            return R(url, 404 if url.endswith("robots.txt") else 500)
    monkeypatch.setattr(h.time, "sleep", lambda s: None)
    c = h.PoliteClient("t", delay=0, jitter=0)
    c._local.session = S()
    r = c.get("https://x.tw/news/1", no_retry=(500,))
    assert r.status == 500 and not r.ok and calls.count("https://x.tw/news/1") == 1
    r = c.get("https://x.tw/news/2")
    assert calls.count("https://x.tw/news/2") == c.max_retries

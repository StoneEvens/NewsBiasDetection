"""Outlet definitions. Everything site-specific lives here.

method:
  seq_id    - articles have sequential integer IDs and the URL works with any section/date
              segment. We find the ID range for the window by binary search, then sample IDs.
  date_seq  - IDs are YYYYMMDD + a per-day sequence number. We sample sequence numbers per day.
  ltn_list  - (no longer used) page through Liberty Times' per-section list API.
  sitemap_list - the site publishes monthly sitemaps listing every article (CTi News); we
              read the months covering the window and sample from those lists.

Outlets with enabled=False are kept for reference but not run unless named in --outlets.

The camp / medium labels are *working labels* for the pilot (common perception), not findings.
"""

OUTLETS = {
    "ltn": dict(
        name="自由時報", camp="green", medium="newspaper", method="seq_id",
        # Liberty Times breaking news shares one ID counter across its sites. The politics URL
        # redirects to the right site for finance, sports, entertainment, health, military,
        # arts, world and novelty stories, but not for society or life stories, so those two
        # are tried next. City-level local news (/news/Taipei/...) has ~20 city paths and is
        # deliberately left out to keep requests reasonable.
        article_urls=[
            "https://news.ltn.com.tw/news/politics/breakingnews/{id}",
            "https://news.ltn.com.tw/news/society/breakingnews/{id}",
            "https://news.ltn.com.tw/news/life/breakingnews/{id}",
        ],
        # The section a redirected page declares is unreliable (entertainment pages say
        # "最新消息", military pages say "健康"), so the section comes from the final URL.
        section_from_url=True,
        anchor_sitemaps=["https://news.ltn.com.tw/ajax/breakingnews/politics/1",
                         "https://news.ltn.com.tw/ajax/breakingnews/world/1",
                         "https://news.ltn.com.tw/sitemap.xml"],
        id_regex=r"breakingnews\\?/(\d+)",
        ids_per_day_guess=1100,
        attempt_factor=12,
    ),
    "setn": dict(
        name="三立新聞網", camp="green", medium="tv", method="seq_id",
        article_url="https://www.setn.com/news/{id}",
        anchor_sitemaps=["https://www.setn.com/sitemapGoogleNews.xml",
                         "https://www.setn.com/sitemap.xml?pagegroupid=6"],
        id_regex=r"setn\.com/(?:news/|News\.aspx\?NewsID=)(\d+)",
        ids_per_day_guess=600,
        # Since late Oct 2026 SETN answers HTTP 500 (not 404) for article numbers that don't
        # exist; 500s alternate with real articles on neighbouring IDs. Treat them as "missing",
        # without retries; a health check still catches a real outage (see collector.py).
        missing_statuses=(404, 410, 500),
    ),
    "udn": dict(
        name="聯合報", camp="blue", medium="newspaper", method="seq_id",
        # The section number in the path is ignored by the site; 7314 is a placeholder.
        article_url="https://udn.com/news/story/7314/{id}",
        # gnews/2 is a sitemap *index*; the collector follows it to the child sitemaps.
        anchor_sitemaps=["https://udn.com/sitemap/gnews/2"],
        id_regex=r"udn\.com/news/story/\d+/(\d+)",
        ids_per_day_guess=1500,
    ),
    "chinatimes": dict(
        name="中國時報", camp="blue", medium="newspaper", method="date_seq",
        # Disabled (2026-10): ~15 requests per article and no permitted bulk source; replaced
        # by CTi News (same owner, Want Want). Run it explicitly with --outlets chinatimes.
        enabled=False,
        # The "-260402" category suffix is ignored by the site.
        article_url="https://www.chinatimes.com/realtimenews/{date}{seq:06d}-260402",
        seq_ranges=[(1, 5000)],
        # Only ~7% of sequence numbers are real-time news pages (the rest belong to the print
        # edition and other China Times products), so this outlet needs many more attempts.
        attempt_factor=25,
    ),
    "ctinews": dict(
        name="中天新聞網", camp="blue", medium="online", method="sitemap_list",
        # Article IDs are random strings (e.g. /news/items/byWjJKOBWY), so they can't be
        # enumerated, but there is one sitemap per month listing every article with its time.
        # The archive starts in January 2026.
        month_sitemap="https://ctinews.com/rss/sitemap-articles-{year:04d}-{month:02d}.xml",
    ),
    "cna": dict(
        name="中央社", camp="baseline", medium="wire", method="date_seq",
        # "aall" category placeholder; the site serves the article under any category code.
        article_url="https://www.cna.com.tw/news/aall/{date}{seq:04d}.aspx",
        seq_ranges=[(1, 450), (5001, 5030)],
    ),
    "pts": dict(
        name="公視新聞網", camp="baseline", medium="public_tv", method="seq_id",
        article_url="https://news.pts.org.tw/article/{id}",
        anchor_sitemaps=["https://news.pts.org.tw/xml/sitemap.xml"],
        id_regex=r"news\.pts\.org\.tw/article/(\d+)",
        ids_per_day_guess=140,
    ),
    "ettoday": dict(
        name="ETtoday新聞雲", camp="commercial", medium="online", method="seq_id",
        # The date segment in the path is ignored by the site.
        article_url="https://www.ettoday.net/news/20260101/{id}.htm",
        # news-sitemap.xml was found stuck in July 2026; the live news list is the fresh anchor.
        anchor_sitemaps=["https://www.ettoday.net/news/news-list.htm",
                         "https://www.ettoday.net/news-sitemap.xml"],
        id_regex=r"ettoday\.net/news/(?:\d{8}/)?(\d+)",
        ids_per_day_guess=1200,
    ),
    "tvbs": dict(
        name="TVBS新聞網", camp="commercial", medium="tv", method="seq_id",
        # The section segment in the path is ignored by the site.
        article_url="https://news.tvbs.com.tw/politics/{id}",
        anchor_sitemaps=["https://news.tvbs.com.tw/sitemap/news-sitemap"],
        id_regex=r"news\.tvbs\.com\.tw/[\w-]+(?:/[\w-]+)?/(\d+)",
        ids_per_day_guess=1000,
    ),
}

# Section fallbacks when the page itself does not declare one.
CNA_CATEGORIES = {
    "aipl": "政治", "aopl": "國際", "acn": "兩岸", "aie": "產經", "asc": "證券",
    "ait": "科技", "ahel": "生活", "asoc": "社會", "aloc": "地方", "acul": "文化",
    "aspt": "運動", "amov": "娛樂", "afe": "財經",
}
LTN_HOSTS = {"ec": "財經", "sports": "體育", "ent": "娛樂", "health": "健康",
             "def": "軍武", "art": "藝文", "talk": "評論"}
LTN_SECTIONS = {
    "politics": "政治", "society": "社會", "life": "生活", "world": "國際",
    "local": "地方", "novelty": "蒐奇", "focus": "焦點",
}

"""A small database with the fetcher's tables, built so every selection rule is exercised.

    python tests/make_fake_db.py test.sqlite

2026-01  run R1 (not finished): cna, ltn      run R2 (finished, completed cna): cna
         -> cna comes from R2 (a run that completed it), ltn from R1 (latest run with it);
            R1's cna articles must be ignored
2026-02  run R3 (finished): cna, ltn, pts
One article fails each of the fetcher's rules: too short, no title, not Chinese, Taigi.
"""
import sqlite3
import sys

SCHEMA = """
CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT, finished_at TEXT,
    window_start TEXT, window_end TEXT, per_day INTEGER, outlets TEXT, notes TEXT,
    label TEXT, unit TEXT, quota INTEGER, complete INTEGER, done_outlets TEXT);
CREATE TABLE samples (run_id TEXT NOT NULL, outlet TEXT NOT NULL, url TEXT NOT NULL,
    pub_day TEXT, PRIMARY KEY (run_id, url));
CREATE TABLE articles (url TEXT PRIMARY KEY, final_url TEXT, outlet TEXT NOT NULL,
    run_id TEXT NOT NULL, published_at TEXT, pub_day TEXT, title TEXT, section TEXT,
    author TEXT, text TEXT, n_chars INTEGER, cjk_ratio REAL, lang TEXT, date_source TEXT,
    http_status INTEGER, fetched_at TEXT NOT NULL, raw_html_gz BLOB);
"""

BODY = ("立法院今天三讀通過修正案，行政院表示將盡快公布施行，各界對於新制上路後的影響"
        "仍有不同看法，相關部會也將持續與地方政府溝通協調。")

RUNS = [  # run_id, started, finished, outlets, label, done_outlets
    ("R1", "2026-02-01T00:00", None, "cna,ltn", "2026-01", ""),
    ("R2", "2026-02-02T00:00", "2026-02-02T05:00", "cna", "2026-01", "cna"),
    ("R3", "2026-03-01T00:00", "2026-03-01T05:00", "cna,ltn,pts", "2026-02", "cna,ltn,pts"),
]

# run, outlet, n good articles, extra (kind) articles
ARTICLES = [
    ("R1", "cna", 2, []),                 # ignored: R2 completed cna for 2026-01
    ("R1", "ltn", 3, ["too_short"]),
    ("R2", "cna", 3, ["no_title"]),
    ("R3", "cna", 2, []),
    ("R3", "ltn", 1, ["not_chinese"]),
    ("R3", "pts", 2, ["taigi"]),
]

EXPECTED_KEPT = {("cna", "2026-01"): 3, ("ltn", "2026-01"): 3, ("cna", "2026-02"): 2,
                 ("ltn", "2026-02"): 1, ("pts", "2026-02"): 2}
EXPECTED_DROPPED = {"too_short": 1, "no_title": 1, "not_chinese": 1, "taigi": 1}


def article(run, outlet, i, kind, month):
    url = f"https://{outlet}.example/{run}/{kind or 'ok'}/{i}"
    day = f"{month}-{10 + i:02d}"
    title, text, lang, section = f"{outlet} 新聞 {i}", BODY, "zh-tw", "政治"
    if kind == "too_short":
        text = "短訊。"
    elif kind == "no_title":
        title = ""
    elif kind == "not_chinese":
        text, lang = "The Legislative Yuan passed the amendment today. " * 3, "en"
    elif kind == "taigi":
        text = BODY + "（新聞標題、導言為台語文）"
    return (url, url, outlet, run, day + "T10:00", day, title, section, "", text, len(text),
            1.0, lang, "jsonld", 200, "2026-03-01T00:00", None)


def build(path):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    months = {}
    for run_id, started, finished, outlets, label, done in RUNS:
        months[run_id] = label
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, started, finished, f"{label}-01", f"{label}-28", 1, outlets, "",
                     label, "week", 10, 1 if finished else 0, done))
    for run, outlet, n_good, extra in ARTICLES:
        kinds = [None] * n_good + extra
        for i, kind in enumerate(kinds):
            a = article(run, outlet, i, kind, months[run])
            con.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", a)
            con.execute("INSERT INTO samples VALUES (?,?,?,?)", (run, outlet, a[0], a[5]))
    con.commit()
    con.close()


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "test.sqlite")

"""SQLite storage. One shared connection guarded by a lock (writes are tiny).

Raw HTML can live in the main database (pilot runs), in a separate file per run (monthly
dataset runs, so each month's ~200 MB of HTML can be uploaded and deleted), or nowhere.
"""
from __future__ import annotations

import gzip
import os
import sqlite3
import threading
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    url           TEXT PRIMARY KEY,   -- URL we requested
    final_url     TEXT,               -- URL after redirects
    outlet        TEXT NOT NULL,
    run_id        TEXT NOT NULL,
    published_at  TEXT,               -- ISO 8601, Asia/Taipei
    pub_day       TEXT,               -- YYYY-MM-DD (Taipei)
    title         TEXT,
    section       TEXT,
    author        TEXT,
    text          TEXT,
    n_chars       INTEGER,
    cjk_ratio     REAL,
    lang          TEXT,               -- declared page language, e.g. zh-tw / id / th
    date_source   TEXT,               -- which rule found the date
    http_status   INTEGER,
    fetched_at    TEXT NOT NULL,
    raw_html_gz   BLOB                -- gzip of the raw HTML, kept for re-extraction
);
CREATE INDEX IF NOT EXISTS idx_articles_outlet_day ON articles(outlet, pub_day);

-- Which fetched articles belong to which run's random sample (probes are fetched but not sampled).
CREATE TABLE IF NOT EXISTS samples (
    run_id TEXT NOT NULL, outlet TEXT NOT NULL, url TEXT NOT NULL, pub_day TEXT,
    PRIMARY KEY (run_id, url)
);

CREATE TABLE IF NOT EXISTS fetch_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT, outlet TEXT, url TEXT, purpose TEXT,
    status     INTEGER, error TEXT, outcome TEXT, at TEXT
);
CREATE INDEX IF NOT EXISTS idx_fetch_log_url ON fetch_log(url);

-- Unused stretches of article IDs found while probing (e.g. TVBS's numbering jumps by ~800,000
-- in 2026), remembered so later months don't have to rediscover them.
CREATE TABLE IF NOT EXISTS id_gaps (
    outlet TEXT NOT NULL, lo INTEGER NOT NULL, hi INTEGER NOT NULL, found_at TEXT,
    verified INTEGER DEFAULT 0,       -- 1 = spot-checked; older unverified rows are ignored
    PRIMARY KEY (outlet, lo, hi)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at TEXT, finished_at TEXT,
    window_start TEXT, window_end TEXT, per_day INTEGER, outlets TEXT, notes TEXT
);
"""

# Columns added after the first version; added to older databases on open.
RUN_COLUMNS = {
    "label": "TEXT",       # month (YYYY-MM) for dataset runs, NULL for pilot runs
    "unit": "TEXT",        # stratum unit: 'day' or 'week'
    "quota": "INTEGER",    # articles per stratum unit (per day / per full week)
    "complete": "INTEGER", # 1 = every outlet reached every stratum's quota for the whole month
    "done_outlets": "TEXT",# outlets that reached every quota (comma-separated)
}

HTML_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    url TEXT PRIMARY KEY, final_url TEXT, outlet TEXT, fetched_at TEXT, raw_html_gz BLOB
);
"""


# 回傳目前的 UTC 時間字串（ISO 格式）。
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# SQLite 資料庫的存取介面，以鎖保護讓多個執行緒可安全寫入。
class DB:
    # 開啟（或建立）資料庫，建立資料表，並為舊版資料庫補上新欄位。
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(articles)")}
        if "lang" not in cols:   # databases created by the first version
            self.conn.execute("ALTER TABLE articles ADD COLUMN lang TEXT")
        gap_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(id_gaps)")}
        if "verified" not in gap_cols:   # gaps stored before spot-checking existed: ignore them
            self.conn.execute("ALTER TABLE id_gaps ADD COLUMN verified INTEGER DEFAULT 0")
        run_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(runs)")}
        for name, typ in RUN_COLUMNS.items():
            if name not in run_cols:
                self.conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {typ}")
        self.conn.commit()
        self.lock = threading.Lock()
        self.html_mode = "db"            # 'db' | 'files' | 'none'
        self.html_conn = None
        self.html_path = None

    # 設定原始 HTML 的存放方式：存在主資料庫、另存到獨立檔案，或不保存。
    def set_html_store(self, mode: str, path: str | None = None) -> None:
        if mode not in ("db", "files", "none"):
            raise ValueError(mode)
        self.close_html_store()
        self.html_mode = mode
        if mode == "files":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self.html_conn = sqlite3.connect(path, check_same_thread=False)
            self.html_conn.executescript(HTML_SCHEMA)
            self.html_path = path

    # 關閉獨立的 HTML 檔案並回傳其路徑（沒有開啟時回傳 None）。
    def close_html_store(self) -> str | None:
        path = self.html_path
        if self.html_conn is not None:
            with self.lock:
                self.html_conn.commit()
                self.html_conn.close()
        self.html_conn, self.html_path = None, None
        return path

    # 檢查某個網址是否已存在於文章資料表。
    def has_article(self, url: str) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1 FROM articles WHERE url=?", (url,)).fetchone() is not None

    # 讀取已抓過文章的快取資訊（發布時間、標題、長度、語言等），沒有則回傳 None。
    def get_article(self, url: str):
        with self.lock:
            cur = self.conn.execute(
                "SELECT published_at, pub_day, final_url, n_chars, title, cjk_ratio, lang, text, section "
                "FROM articles WHERE url=?", (url,))
            row = cur.fetchone()
        if row is None:
            return None
        return dict(zip(["published_at", "pub_day", "final_url", "n_chars", "title",
                         "cjk_ratio", "lang", "text", "section"], row))

    # 更新一篇已存文章的分類（例如分類規則改了之後重新標記）。
    def update_section(self, url: str, section: str) -> None:
        with self.lock:
            self.conn.execute("UPDATE articles SET section=? WHERE url=?", (section, url))
            self.conn.commit()

    # 儲存或更新一篇文章；原始 HTML 壓縮後依設定存入主資料庫、獨立檔案，或不保存。
    def save_article(self, rec: dict, raw_html: str) -> None:
        rec = dict(rec)
        gz = gzip.compress(raw_html.encode("utf-8")) if raw_html else None
        rec["raw_html_gz"] = gz if self.html_mode == "db" else None
        rec.setdefault("fetched_at", now_iso())
        if self.html_mode == "files" and gz is not None:
            with self.lock, self.html_conn:
                self.html_conn.execute(
                    "INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?)",
                    (rec["url"], rec.get("final_url"), rec.get("outlet"), rec["fetched_at"], gz))
        cols = ",".join(rec)
        qs = ",".join("?" * len(rec))
        updates = ",".join(f"{k}=excluded.{k}" for k in rec if k != "url")
        with self.lock, self.conn:
            self.conn.execute(
                f"INSERT INTO articles ({cols}) VALUES ({qs}) "
                f"ON CONFLICT(url) DO UPDATE SET {updates}", list(rec.values()))

    # 檢查某個網址之前是否回傳過 404/410，避免重複請求不存在的頁面。
    def known_missing(self, url: str) -> bool:
        """True if an earlier fetch of this URL said "no article" (404/410, or an outlet-specific
        status such as SETN's 500, logged with error='missing'), so we don't ask again."""
        with self.lock:
            return self.conn.execute(
                "SELECT 1 FROM fetch_log WHERE url=? AND (status IN (404, 410) OR error='missing') LIMIT 1",
                (url,)).fetchone() is not None

    # 記錄一段沒有文章的 ID 區間（探測時發現的編號跳號）。
    def add_gap(self, outlet: str, lo: int, hi: int) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO id_gaps (outlet, lo, hi, found_at, verified) "
                              "VALUES (?,?,?,?,1)", (outlet, lo, hi, now_iso()))

    # 讀取某家媒體已確認的空白 ID 區間（重疊的區間會合併）。
    def gaps(self, outlet: str) -> list[tuple[int, int]]:
        with self.lock:
            rows = sorted(self.conn.execute(
                "SELECT lo, hi FROM id_gaps WHERE outlet=? AND verified=1", (outlet,)))
        merged: list[list[int]] = []
        for lo, hi in rows:
            if merged and lo <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        return [(a, b) for a, b in merged]

    # 取出某個月份中某家媒體以前抽到的樣本（最近的執行排在前面；可只取某一次執行），供補抽時重複使用。
    def prior_samples(self, label: str, outlet: str, run_id: str | None = None) -> list[dict]:
        cols = ["url", "pub_day", "final_url", "n_chars", "title", "lang", "text", "section"]
        only = " AND s.run_id=?" if run_id else ""
        with self.lock:
            rows = self.conn.execute(
                "SELECT s.url, s.pub_day, a.final_url, a.n_chars, a.title, a.lang, a.text, a.section "
                "FROM samples s JOIN runs r ON r.run_id = s.run_id JOIN articles a ON a.url = s.url "
                f"WHERE r.label=? AND s.outlet=?{only} ORDER BY r.started_at DESC, r.rowid DESC",
                (label, outlet) + ((run_id,) if run_id else ())).fetchall()
        return [dict(zip(cols, r)) for r in rows]

    # 把一篇文章標記為某次執行的抽樣樣本。
    def mark_sampled(self, run_id: str, outlet: str, url: str, day: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT OR IGNORE INTO samples VALUES (?,?,?,?)",
                              (run_id, outlet, url, day))

    # 在請求紀錄表中記下一次抓取的網址、目的、狀態與結果。
    def log(self, run_id, outlet, url, purpose, status, error, outcome) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO fetch_log (run_id,outlet,url,purpose,status,error,outcome,at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (run_id, outlet, url, purpose, status, error, outcome, now_iso()))

    # 檢查某個執行編號是否已經存在。
    def run_exists(self, run_id: str) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is not None

    # 記錄一次新執行的設定（時間範圍、抽樣單位與篇數、媒體清單、月份標籤）。
    def start_run(self, run_id, start, end, per_day, outlets, label=None, unit="day",
                  quota=None) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, started_at, finished_at, window_start, "
                "window_end, per_day, outlets, notes, label, unit, quota, complete) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, now_iso(), None, start, end, per_day, ",".join(outlets), None,
                 label, unit, quota if quota is not None else per_day, 0))

    # 記錄一次執行的結束時間、摘要、哪些媒體已抽滿，以及是否全部完成。
    def finish_run(self, run_id, notes: str = "", done_outlets=(), complete: bool = False) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE runs SET finished_at=?, notes=?, done_outlets=?, complete=? WHERE run_id=?",
                (now_iso(), notes, ",".join(done_outlets), int(complete), run_id))

    # 查詢某個月份中，每家已抽滿的媒體是由哪一次執行完成的（取最近一次）。
    def done_outlets(self, label: str) -> dict[str, str]:
        """{outlet: run_id} for outlets that already have a complete sample for this month."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT run_id, done_outlets FROM runs WHERE label=? AND finished_at IS NOT NULL "
                "ORDER BY started_at, rowid", (label,)).fetchall()
        out: dict[str, str] = {}
        for run_id, outs in rows:
            for o in filter(None, (outs or "").split(",")):
                out[o] = run_id      # later runs override earlier ones
        return out

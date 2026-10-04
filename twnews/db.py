"""SQLite storage. One shared connection guarded by a lock (writes are tiny)."""
from __future__ import annotations

import gzip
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

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at TEXT, finished_at TEXT,
    window_start TEXT, window_end TEXT, per_day INTEGER, outlets TEXT, notes TEXT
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
        self.lock = threading.Lock()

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

    # 儲存或更新一篇文章，原始 HTML 會先壓縮後再存入。
    def save_article(self, rec: dict, raw_html: str) -> None:
        rec = dict(rec)
        rec["raw_html_gz"] = gzip.compress(raw_html.encode("utf-8")) if raw_html else None
        rec.setdefault("fetched_at", now_iso())
        cols = ",".join(rec)
        qs = ",".join("?" * len(rec))
        updates = ",".join(f"{k}=excluded.{k}" for k in rec if k != "url")
        with self.lock, self.conn:
            self.conn.execute(
                f"INSERT INTO articles ({cols}) VALUES ({qs}) "
                f"ON CONFLICT(url) DO UPDATE SET {updates}", list(rec.values()))

    # 檢查某個網址之前是否回傳過 404/410，避免重複請求不存在的頁面。
    def known_missing(self, url: str) -> bool:
        """True if an earlier fetch of this URL returned 404/410 (so we don't ask again)."""
        with self.lock:
            return self.conn.execute(
                "SELECT 1 FROM fetch_log WHERE url=? AND status IN (404, 410) LIMIT 1",
                (url,)).fetchone() is not None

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

    # 記錄一次新執行的設定（時間範圍、每日篇數、媒體清單）。
    def start_run(self, run_id, start, end, per_day, outlets) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?)",
                (run_id, now_iso(), None, start, end, per_day, ",".join(outlets), None))

    # 記錄一次執行的結束時間與摘要。
    def finish_run(self, run_id, notes: str = "") -> None:
        with self.lock, self.conn:
            self.conn.execute("UPDATE runs SET finished_at=?, notes=? WHERE run_id=?",
                              (now_iso(), notes, run_id))

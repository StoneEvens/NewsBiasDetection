"""Polite HTTP client: per-host rate limiting, robots.txt checks, retries."""
from __future__ import annotations

import random
import threading
import time
import urllib.robotparser
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

import requests


# 一次 HTTP 請求的結果：最終網址、狀態碼、內容與錯誤訊息。
@dataclass
class Response:
    url: str            # final URL after redirects
    status: int
    text: str
    error: Optional[str] = None

    # 回傳這次請求是否成功（狀態碼 200 且沒有錯誤）。
    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None


# 有禮貌的 HTTP 用戶端：限制每個網站的請求頻率、遵守 robots.txt，並在錯誤時重試。
class PoliteClient:
    """Thread-safe client. Each host is hit at most once per `delay` seconds."""

    # 設定 User-Agent、請求間隔、逾時與重試次數，並初始化內部狀態。
    def __init__(self, user_agent: str, delay: float = 2.0, jitter: float = 0.5,
                 timeout: float = 20.0, max_retries: int = 3):
        self.user_agent = user_agent
        self.delay = delay
        self.jitter = jitter
        self.timeout = timeout
        self.max_retries = max_retries
        self._local = threading.local()   # one requests.Session per thread
        self._next_ok: dict[str, float] = {}
        self._host_locks: dict[str, threading.Lock] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._meta_lock = threading.Lock()
        self.request_count = 0

    # ---- internals -------------------------------------------------
    # 取得目前執行緒專用的 requests 連線（每個執行緒各一個，確保執行緒安全）。
    @property
    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": self.user_agent,
                              "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.5"})
            self._local.session = s
        return s

    # 取得某個網站專用的鎖，確保同一網站的請求依序進行。
    def _host_lock(self, host: str) -> threading.Lock:
        with self._meta_lock:
            return self._host_locks.setdefault(host, threading.Lock())

    # 等到可以對該網站發出下一個請求的時間（每站至少間隔 delay 秒）。
    def _wait_turn(self, host: str) -> None:
        with self._host_lock(host):
            now = time.monotonic()
            wait = self._next_ok.get(host, 0.0) - now
            if wait > 0:
                time.sleep(wait)
            self._next_ok[host] = time.monotonic() + self.delay + random.uniform(0, self.jitter)

    # 下載並快取某網站的 robots.txt 規則。
    def _robots_for(self, scheme: str, host: str) -> urllib.robotparser.RobotFileParser:
        key = f"{scheme}://{host}"
        with self._meta_lock:
            rp = self._robots.get(key)
        if rp is not None:
            return rp
        rp = urllib.robotparser.RobotFileParser()
        try:
            self._wait_turn(host)
            r = self._session.get(f"{key}/robots.txt", timeout=self.timeout)
            self.request_count += 1
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            elif r.status_code in (401, 403):
                rp.disallow_all = True
            else:
                rp.allow_all = True
        except requests.RequestException:
            rp.allow_all = True  # unreachable robots.txt: treat as allowed
        with self._meta_lock:
            self._robots[key] = rp
        return rp

    # 檢查 robots.txt 是否允許抓取某個網址。
    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        return self._robots_for(parts.scheme, parts.netloc).can_fetch(self.user_agent, url)

    # ---- public ----------------------------------------------------
    # 抓取一個網址：先檢查 robots.txt、遵守頻率限制，遇到 429 或伺服器錯誤時等待後重試
    # （no_retry 列出的狀態碼不重試，直接回傳，例如三立用 500 表示文章不存在）。
    def get(self, url: str, no_retry: tuple = ()) -> Response:
        if not self.allowed(url):
            return Response(url, 0, "", error="disallowed_by_robots")
        host = urlsplit(url).netloc
        backoff = 5.0
        last_err = None
        for _ in range(self.max_retries):
            self._wait_turn(host)
            try:
                r = self._session.get(url, timeout=self.timeout, allow_redirects=True)
                self.request_count += 1
            except requests.RequestException as e:
                last_err = type(e).__name__
                time.sleep(backoff)
                backoff *= 2
                continue
            if r.status_code in no_retry:
                return Response(r.url, r.status_code, "", error=f"http_{r.status_code}")
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.isdigit() else backoff)
                backoff *= 2
                last_err = f"http_{r.status_code}"
                continue
            if not r.encoding or r.encoding.lower() == "iso-8859-1":
                r.encoding = r.apparent_encoding or "utf-8"
            return Response(r.url, r.status_code, r.text)
        return Response(url, 0, "", error=last_err or "failed")

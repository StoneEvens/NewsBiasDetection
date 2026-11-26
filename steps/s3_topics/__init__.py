"""S3 主題分類

負責人：士瑋（原型由棨翔建立；CAP 雙模型與交付檔見 D-019）
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations

from common.io import read_jsonl
from common.paths import data_path, latest_version
from steps.s3_topics.topics import LMStudio, label_all, run_topics
from steps.s3_topics.cap import run_cap
from steps.s3_topics.deliver import run_deliver

def _load(name: str, version: int | None = None) -> list[dict]:
    v = version if version is not None else latest_version("s3", name)
    return read_jsonl(data_path("s3", name, v))


def load_topics(version: int | None = None) -> list[dict]:
    """讀 s3_topics；不指定版本時讀最新版。"""
    return _load("topics", version)


def in_scope_ids(version: int | None = None) -> set[str]:
    """研究範圍內的 article_id（契約的 in_scope 欄位）。範圍為全部主題（D-007），s3_topics_v1 起每篇都是 true（D-019）。"""
    return {r["article_id"] for r in load_topics(version) if r["in_scope"]}


__all__ = ["load_topics", "in_scope_ids", "run_topics", "run_cap", "run_deliver",
           # S4 用同一個語言模型客戶端與快取標注框架
           "LMStudio", "label_all"]

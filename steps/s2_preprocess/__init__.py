"""S2 前處理與切分

負責人：士瑋（原型由棨翔建立；清理、dup_group 與切分依 D-019 改寫，見 worklog）
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations

from common.io import read_jsonl
from common.paths import data_path, latest_version
from steps.s2_preprocess.clean import clean_articles, name_regex, normalize, read_patterns
from steps.s2_preprocess.lines import run_clean   # D-019：以行為單位的清理（clean.py 的原型留給 S4）
from steps.s2_preprocess.deliver import article_id, run_deliver
from steps.s2_preprocess.segment import ckip_input, segment_cached, tidy_tokens, run_segment

def _load(name: str, version: int | None = None, dataset: str | None = None) -> list[dict]:
    """dataset：news 或 cook，None = 這次執行的資料集（Plan D）。"""
    v = version if version is not None else latest_version("s2", name, dataset=dataset)
    return read_jsonl(data_path("s2", name, v, dataset=dataset))


def load_articles(version: int | None = None, dataset: str | None = None) -> list[dict]:
    """讀 s2_articles；不指定版本時讀最新版。"""
    return _load("articles", version, dataset)


__all__ = ["load_articles", "article_id", "run_clean", "run_segment", "run_deliver",
           # S4 用同一套清理與斷詞處理 Cook 的文章
           "clean_articles", "name_regex", "normalize", "read_patterns",
           "ckip_input", "segment_cached", "tidy_tokens"]

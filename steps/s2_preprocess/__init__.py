"""S2 前處理與切分

負責人：士瑋（原型由棨翔建立，見 worklog）
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations

from common.io import read_jsonl
from common.paths import data_path, latest_version
from steps.s2_preprocess.clean import clean_articles, name_regex, normalize, read_patterns, run_clean
from steps.s2_preprocess.deliver import article_id, run_deliver
from steps.s2_preprocess.segment import ckip_input, segment_cached, tidy_tokens, run_segment

def _load(name: str, version: int | None = None) -> list[dict]:
    v = version if version is not None else latest_version("s2", name)
    return read_jsonl(data_path("s2", name, v))


def load_articles(version: int | None = None) -> list[dict]:
    """讀 s2_articles；不指定版本時讀最新版。"""
    return _load("articles", version)


__all__ = ["load_articles", "article_id", "run_clean", "run_segment", "run_deliver",
           # S4 用同一套清理與斷詞處理 Cook 的文章
           "clean_articles", "name_regex", "normalize", "read_patterns",
           "ckip_input", "segment_cached", "tidy_tokens"]

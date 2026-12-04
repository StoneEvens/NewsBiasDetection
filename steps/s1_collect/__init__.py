"""S1 取樣：從新聞蒐集工具（tools/news_collection）的資料庫選出分析用的文章

負責人：棨翔
公開介面：其他步驟只能 import 這個檔案列出的名稱，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations

from common.config import read_jsonl_gz
from steps.s1_collect.load import cap_per_month, run_load


def load_dataset(cfg) -> list[dict]:
    """S1 選出的文章（output/<dataset>/s1/articles.jsonl.gz）：doc_id（網址）、outlet、month、pub_day、section、title、text。"""
    return list(read_jsonl_gz(cfg.step_dir("load") / "articles.jsonl.gz"))


__all__ = ["load_dataset", "run_load", "cap_per_month"]

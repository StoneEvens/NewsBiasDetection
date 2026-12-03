"""S4 框架標注

負責人：襄茗（S4a 與 S4b gold set；原型與 Cook 資料集由棨翔建立，見 worklog）
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations

from common.io import read_jsonl
from common.paths import data_path, latest_version
from steps.s4_frames.cook import run_cook
from steps.s4_frames.llm_labels import coder_labels, run_llm_labels
from steps.s4_frames.deliver import run_deliver

def _load(name: str, version: int | None = None) -> list[dict]:
    v = version if version is not None else latest_version("s4", name)
    return read_jsonl(data_path("s4", name, v))


def load_frames_llm(version: int | None = None) -> list[dict]:
    """讀 s4_frames_llm（兩個模型投票的框架標籤；frames 為強度最高的至多 3 個，frames_all 為全部，D-022）。"""
    return _load("frames_llm", version)


def load_gold(version: int | None = None) -> list[dict]:
    """讀 s4_gold（人工標注，每位標注者一列）。"""
    return _load("gold", version)


__all__ = ["load_frames_llm", "load_gold", "run_llm_labels", "run_cook", "run_deliver",
           "coder_labels"]   # Cook 兩位標注者各自的標籤（S6 比較用）

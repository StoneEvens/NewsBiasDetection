"""S4 框架標注

負責人：襄茗（S4a 與 S4b gold set；原型與 Cook 資料集由棨翔建立，見 worklog）
Cook et al. 的文章是自己的資料集（--dataset cook，Plan D）：S1 到 S5 照同一套步驟處理，
S4 在 cook 上另寫 s4_gold（兩位標注者）；cut-off 由 tools/cutoffs 擬合，S4 只讀檔。
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations

from common.io import read_jsonl
from common.paths import data_path, latest_version
from steps.s4_frames.llm_labels import coder_labels, load_definitions, run_llm_labels, settings, source_name
from steps.s4_frames.deliver import run_deliver

def _load(name: str, version: int | None = None, dataset: str | None = None) -> list[dict]:
    """dataset：news 或 cook，None = 這次執行的資料集（Plan D）。"""
    v = version if version is not None else latest_version("s4", name, dataset=dataset)
    return read_jsonl(data_path("s4", name, v, dataset=dataset))


def load_frames_llm(version: int | None = None, dataset: str | None = None) -> list[dict]:
    """讀 s4_frames_llm（兩個模型投票的框架標籤；frames 為強度最高的至多 3 個，frames_all 為全部，D-022）。"""
    return _load("frames_llm", version, dataset)


def load_gold(version: int | None = None, dataset: str | None = None) -> list[dict]:
    """讀 s4_gold（人工標注，每位標注者一列）。"""
    return _load("gold", version, dataset)


__all__ = ["load_frames_llm", "load_gold", "run_llm_labels", "run_deliver",
           "coder_labels",                                  # Cook 兩位標注者各自的標籤
           "load_definitions", "settings", "source_name"]   # 給 tools/cutoffs（Plan D）

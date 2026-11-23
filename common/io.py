"""讀寫交付檔，並在旁邊寫說明檔（協作規範第 1 節「說明檔」）。

只處理一篇一列的 JSONL。S5 之後的大型數值資料格式由負責人定案，
定案後在該步驟的 io 模組實作，不要放進這裡。
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path: Path, rows: Iterable[dict], overwrite: bool = False) -> int:
    """寫出 JSONL。預設不覆蓋舊檔：內容有改就升版本（協作規範第 1 節）。"""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} 已存在；內容有改請升版本，不要覆蓋")
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return out.stdout.strip() + ("（有未 commit 的修改）" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def write_sidecar(data_file: Path, *, params: dict, n_rows: int, checks: list[str],
                  known_issues: list[str] | None = None, notes: str = "") -> Path:
    """在交付檔旁寫同名 .md：產生日期、commit、參數、篇數、已知問題、檢查結果。"""
    data_file = Path(data_file)
    md = data_file.with_suffix(".md")
    lines = [
        f"# {data_file.name}",
        "",
        f"- 產生時間：{datetime.now():%Y-%m-%d %H:%M}",
        f"- 程式 commit：{git_commit()}",
        f"- 筆數：{n_rows}",
        "- 參數：",
        *[f"  - {k}: {v}" for k, v in params.items()],
        "- 交付前檢查：",
        *[f"  - {c}" for c in checks],
        "- 已知問題：",
        *([f"  - {x}" for x in known_issues] if known_issues else ["  - 無"]),
    ]
    if notes:
        lines += ["", notes]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md

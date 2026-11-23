"""資料檔的位置與檔名規則。

資料含全文，不進 repo。每個人把共用 Google Drive 的 data 資料夾同步到自己電腦，
或用環境變數 NBD_DATA 指過去；沒設定時預設用 repo 底下的 output/（已在 .gitignore，提議 D-006）。

檔名規則（協作規範第 1 節）：步驟編號_名稱_v版本.副檔名，例如 s2_articles_v1.jsonl。
每個步驟的資料放在自己的子資料夾：<NBD_DATA>/s2/s2_articles_v1.jsonl。
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    return Path(os.environ.get("NBD_DATA", REPO_ROOT / "output")).expanduser()


def data_path(step: str, name: str, version: int, ext: str = "jsonl") -> Path:
    """data_path("s2", "articles", 1) -> <NBD_DATA>/s2/s2_articles_v1.jsonl"""
    if not re.fullmatch(r"s[0-9]", step):
        raise ValueError(f"step 要寫成 s1 到 s8，收到 {step!r}")
    return data_root() / step / f"{step}_{name}_v{version}.{ext}"


def latest_version(step: str, name: str, ext: str = "jsonl") -> int:
    """回傳目前最大的版本號；找不到任何版本時丟出 FileNotFoundError。"""
    folder = data_root() / step
    pat = re.compile(rf"{step}_{re.escape(name)}_v(\d+)\.{re.escape(ext)}$")
    versions = [int(m.group(1)) for p in folder.glob(f"{step}_{name}_v*.{ext}")
                if (m := pat.match(p.name))]
    if not versions:
        raise FileNotFoundError(f"{folder} 裡沒有 {step}_{name}_v*.{ext}，確認 NBD_DATA 設定")
    return max(versions)

"""資料檔的位置與檔名規則。

資料含全文，不進 repo。每個人把共用 Google Drive 的 data 資料夾同步到自己電腦，
或用環境變數 NBD_DATA 指過去；沒設定時預設用 repo 底下的 output/（已在 .gitignore，提議 D-006）。

檔名規則（協作規範第 1 節）：步驟編號_名稱_v版本.副檔名，例如 s2_articles_v1.jsonl。
每個資料集一個資料夾，每個步驟在其中有自己的子資料夾（Plan D）：<NBD_DATA>/<資料集>/s2/s2_articles_v1.jsonl。
資料集：news（我們的新聞，預設）與 cook（Cook et al. 的標注資料）。執行時的資料集由 `--dataset`
決定（common.runner 設定環境變數 NBD_DATASET）；load_* 也可以指定 dataset 讀另一個資料集。
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


DATASETS = ("news", "cook")


def current_dataset() -> str:
    """這次執行的資料集（NBD_DATASET，預設 news）。"""
    d = os.environ.get("NBD_DATASET", "news")
    if d not in DATASETS:
        raise ValueError(f"資料集只能是 {'、'.join(DATASETS)}，NBD_DATASET 是 {d!r}")
    return d


def base_root() -> Path:
    """放各資料集的資料夾：NBD_DATA，沒設定時是 repo 的 output/。"""
    return Path(os.environ.get("NBD_DATA", REPO_ROOT / "output")).expanduser()


def data_root(dataset: str | None = None) -> Path:
    """資料集的資料夾：<NBD_DATA>/<資料集>/（不指定時用這次執行的資料集）。"""
    d = dataset or current_dataset()
    if d not in DATASETS:
        raise ValueError(f"資料集只能是 {'、'.join(DATASETS)}，收到 {d!r}")
    return base_root() / d


def data_path(step: str, name: str, version: int, ext: str = "jsonl", dataset: str | None = None) -> Path:
    """data_path("s2", "articles", 1) -> <NBD_DATA>/news/s2/s2_articles_v1.jsonl"""
    if not re.fullmatch(r"s[0-9]", step):
        raise ValueError(f"step 要寫成 s1 到 s8，收到 {step!r}")
    return data_root(dataset) / step / f"{step}_{name}_v{version}.{ext}"


def latest_version(step: str, name: str, ext: str = "jsonl", dataset: str | None = None) -> int:
    """回傳目前最大的版本號；找不到任何版本時丟出 FileNotFoundError。"""
    folder = data_root(dataset) / step
    pat = re.compile(rf"{step}_{re.escape(name)}_v(\d+)\.{re.escape(ext)}$")
    versions = [int(m.group(1)) for p in folder.glob(f"{step}_{name}_v*.{ext}")
                if (m := pat.match(p.name))]
    if not versions:
        raise FileNotFoundError(f"{folder} 裡沒有 {step}_{name}_v*.{ext}，確認 NBD_DATA 設定")
    return max(versions)

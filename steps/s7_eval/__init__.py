"""S7 評估工具（eval 模組）

負責人：建幃（與士瑋）
公開介面：其他步驟只能 import 這個檔案列出的名稱。

用法（每個負責人交付前自己跑）：

    from steps.s7_eval import NODES, write_metrics
    rows = NODES["E1"](articles)
    write_metrics(rows, "E1")

或用命令列：python -m steps.s7_eval.run E1
E4 已接上 S5 矩陣檢查：python -m steps.s7_eval.run E4
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from common.paths import data_root
from steps.s7_eval.nodes import NODES, Metric

FIELDS = ["node", "metric", "value", "threshold", "passed", "n", "note"]


def write_metrics(metrics: list[Metric], tag: str) -> Path:
    """每次執行寫一份帶時間的結果，放在 <NBD_DATA>/s7/runs/，主會時比較前後變化。

    正式的 s7_metrics_v1.csv 由建幃在 S7b 彙整，不在這裡產生。
    """
    return _write_metrics(metrics, tag, data_root() / "s7")


def _write_metrics(metrics: list[Metric], tag: str, output_dir: Path) -> Path:
    out = output_dir / "runs" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for m in metrics:
            w.writerow(m.row())
    return out


__all__ = ["NODES", "Metric", "write_metrics"]

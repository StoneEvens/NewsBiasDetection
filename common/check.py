"""交付前檢查的命令列入口。

    python -m common.check s2_articles path/to/s2_articles_v1.jsonl
    python -m common.check s3_topics path/to/s3_topics_v1.jsonl --s2 path/to/s2_articles_v1.jsonl

全部通過時結束碼為 0，可以直接貼進說明檔與工作紀錄。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from common.contracts import CONTRACTS, check_against_s2, validate
from common.io import read_jsonl


def _csv_value(v: str):
    """CSV 讀進來都是字串：空白 -> None，True/False -> bool，整數、小數 -> 數字，其餘維持字串（D-023）。"""
    if v == "":
        return None
    if v in ("True", "true", "False", "false"):
        return v in ("True", "true")
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def load(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            return [{k: _csv_value(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return read_jsonl(path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("contract", choices=sorted(CONTRACTS))
    p.add_argument("path", type=Path)
    p.add_argument("--s2", type=Path, help="s2_articles 檔，用來檢查 article_id 一一對應")
    p.add_argument("--dataset", choices=["news", "cook"], default=None,
                   help="資料集；cook 不檢查媒體與 70/20/10 比例（Plan D）。預設：從路徑的 <資料集>/ 判斷，否則 news")
    a = p.parse_args(argv)

    dataset = a.dataset or next((d for d in ("cook", "news") if d in a.path.resolve().parts), "news")
    rows = load(a.path)
    errs = validate(a.contract, rows, dataset)
    if a.s2:
        errs += check_against_s2(rows, read_jsonl(a.s2))
    print(f"{a.path.name}：{len(rows)} 列，契約 {a.contract}（資料集 {dataset}）")
    if errs:
        print("未通過：")
        for e in errs:
            print(f"  - {e}")
        return 1
    print("全部通過")
    return 0


if __name__ == "__main__":
    sys.exit(main())

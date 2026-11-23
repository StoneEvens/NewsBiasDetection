"""在最新版交付檔上跑一個評估節點。

    python -m steps.s7_eval.run E1
    python -m steps.s7_eval.run E2

目前接好 E1、E2；其他節點的輸入要等 S4–S6 的格式定案後，由建幃在 INPUTS 補上。
"""
from __future__ import annotations

import argparse
import sys

from steps.s7_eval import NODES, write_metrics


def _e1():
    from steps.s2_preprocess import load_articles
    return (load_articles(),)


def _e2():
    from steps.s3_topics import load_topics
    return (load_topics(),)


INPUTS = {"E1": _e1, "E2": _e2}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("node", choices=sorted(NODES))
    a = p.parse_args(argv)
    if a.node not in INPUTS:
        print(f"{a.node} 的輸入還沒接好，見 steps/s7_eval/run.py 的 INPUTS")
        return 2
    metrics = NODES[a.node](*INPUTS[a.node]())
    for m in metrics:
        print(f"{m.node}\t{m.metric}\t{m.value}\tpassed={m.passed}")
    print(f"已寫入 {write_metrics(metrics, a.node)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

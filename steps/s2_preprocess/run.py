"""S2：清理（output/<dataset>/s2/clean/）、CKIP 斷詞（output/<dataset>/s2/segment/），以及產生交付檔 s2_articles_v<版本>.jsonl。

    python -m steps.s2_preprocess.run              清理與斷詞
    python -m steps.s2_preprocess.run deliver      交付檔（版本由 config 的 preprocess.deliver_version 決定）"""
import sys

from common.runner import main
from steps.s2_preprocess import run_clean, run_deliver, run_segment

PARTS = {"clean": lambda cfg, limit: run_clean(cfg), "segment": lambda cfg, limit: run_segment(cfg),
         "deliver": lambda cfg, limit: run_deliver(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__, default=['clean', 'segment']))

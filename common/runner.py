"""Command line shared by every step's run.py and the root run.py."""
import argparse
import sys
import time
from pathlib import Path

from common.config import load_config, log, setup_logging

ROOT = Path(__file__).resolve().parent.parent


def main(parts, doc, argv=None, default=None):
    """parts: {name: function(cfg, limit)}; runs the named parts in the order given."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", choices=[*parts, "all"], default=None,
                   help=f"which part(s) to run (default: {', '.join(default or ['all'])})")
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--dataset", default="news", choices=["news", "cook"],
                   help="which articles: news (ours, default) or cook (Cook et al.'s coded articles; Plan D)")
    p.add_argument("--limit", type=int, default=None,
                   help="topics, llm_labels: ask the model about at most N new articles (a quick trial)")
    a = p.parse_args(argv)
    setup_logging()
    import os
    os.environ["NBD_DATASET"] = a.dataset         # load_* and data_path() follow the run's dataset
    cfg = load_config(a.config, dataset=a.dataset)
    log.info("Dataset: %s (%s)", a.dataset, cfg.output_root())
    names = (default or list(parts)) if not a.part or "all" in a.part else a.part
    for name in names:
        t = time.time()
        log.info("=== %s ===", name)
        parts[name](cfg, a.limit)
        log.info("=== %s finished in %.1f min ===", name, (time.time() - t) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(0)

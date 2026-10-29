"""NewsBiasDetectionProgram: run one step of the analysis.

    python run.py load      step 1: pick the article sample from the fetcher's database
    python run.py clean     step 2: remove bylines, repeated templates and media names
    python run.py segment   step 3: split the articles into words (CKIP)
    python run.py embed     step 4: vocabulary, word vectors and axis vectors (Qwen3-Embedding)
    python run.py score     step 5: bias and intensity of every article on every axis
    python run.py cook      step 6: score the Cook et al. labelled articles on the same scale
    python run.py topics    step 7: one topic per article for both sets (local LLM, LM Studio)

Options:
    --config FILE   settings file (default: config.yaml in this folder)
    --limit N       topics only: label at most N new articles (a quick trial)

Each step writes to its own folder in output/ (see README.md). The plan behind each step is
in docs/plans/.
"""
import argparse
import sys
import time
from pathlib import Path

from newsbias.common import load_config, log, setup_logging

STEPS = ["load", "clean", "segment", "embed", "score", "cook", "topics"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=STEPS)
    p.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    p.add_argument("--limit", type=int, default=None,
                   help="topics only: ask the model about at most N new articles (a quick trial)")
    a = p.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    t = time.time()
    log.info("=== %s ===", a.step)
    if a.step == "load":
        from newsbias.load import run_load
        run_load(cfg)
    elif a.step == "clean":
        from newsbias.clean import run_clean
        run_clean(cfg)
    elif a.step == "segment":
        from newsbias.segment import run_segment
        run_segment(cfg)
    elif a.step == "embed":
        from newsbias.embed import run_embed
        run_embed(cfg)
    elif a.step == "score":
        from newsbias.score import run_score
        run_score(cfg)
    elif a.step == "cook":
        from newsbias.cook import run_cook
        run_cook(cfg)
    elif a.step == "topics":
        from newsbias.topics import run_topics
        run_topics(cfg, limit=a.limit)
    log.info("=== %s finished in %.1f min ===", a.step, (time.time() - t) / 60)


if __name__ == "__main__":
    sys.exit(main())

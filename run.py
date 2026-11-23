"""Run the pipeline, or any part of it, in order.

    python run.py all              every part below, in this order
    python run.py load             S1: pick the article sample from the collector's database
    python run.py clean            S2: remove bylines, repeated templates and media names
    python run.py segment          S2: split the articles into words (CKIP)
    python run.py embed            S5: vocabulary, word vectors and axis vectors (Qwen3-Embedding, GPU)
    python run.py score            S5: bias and intensity of every article on every axis
    python run.py cook             S4: the Cook et al. labelled articles through S2 and S5
    python run.py topics           S3: one topic per article for both sets (local LLM, LM Studio)
    python run.py llm_labels       S4: frame labels from local LLMs (Qwen + Gemma, share cut-offs)
    python run.py frames           S6: frame essences, weighted projection, designs A and B
    python run.py deliver          S2: write the s2_articles deliverable (not part of "all")

The order follows the data, not the step numbers: S4's Cook set needs S5's vocabulary, S3 needs
the Cook set, and S4's labels need S3's topics. Each step's own command is
python -m steps.<step>.run (see each step's README.md). Output: output/ (or NBD_DATA).

Options:
    --config FILE   settings file (default: config.yaml in this folder)
    --limit N       topics, llm_labels: ask about at most N new articles per set (a quick trial)
"""
import sys

from common.runner import main
from steps.s1_collect import run_load
from steps.s2_preprocess import run_clean, run_deliver, run_segment
from steps.s3_topics import run_topics
from steps.s4_frames import run_cook, run_llm_labels
from steps.s5_microframe import run_embed, run_score
from steps.s6_frame_model import run_frames

PARTS = {
    "load": lambda cfg, limit: run_load(cfg),
    "clean": lambda cfg, limit: run_clean(cfg),
    "segment": lambda cfg, limit: run_segment(cfg),
    "embed": lambda cfg, limit: run_embed(cfg),
    "score": lambda cfg, limit: run_score(cfg),
    "cook": lambda cfg, limit: run_cook(cfg),
    "topics": lambda cfg, limit: run_topics(cfg, limit=limit),
    "llm_labels": lambda cfg, limit: run_llm_labels(cfg, limit=limit),
    "frames": lambda cfg, limit: run_frames(cfg),
    "deliver": lambda cfg, limit: run_deliver(cfg),
}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__, default=[p for p in PARTS if p != "deliver"]))

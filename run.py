"""Run the pipeline, or any part of it, in order, on one dataset (Plan D).

    python run.py all [--dataset news|cook]   every part below except compare, in this order
    python run.py load            S1: news: sample from the collector's database; cook: Cook et al.'s articles
    python run.py clean           S2: cleaning (news: line-based, D-019; cook: the prototype's, Cook's lists)
    python run.py segment         S2: CKIP word segmentation (GPU)
    python run.py s2_deliver      S2: s2_articles (split: news by month, D-019; cook Cook et al.'s own)
    python run.py cap             S3: CAP topic by the two models (cap.models; vLLM or LM Studio)
    python run.py s3_deliver      S3: s3_topics
    python run.py llm_labels      S4: frame strengths by the two models; the vote with the cut-off file
    python run.py s4_deliver      S4: s4_frames_llm (cook: also s4_gold, the coders)
    python run.py embed           S5: news: vocabulary and vectors (GPU); cook: counts with news's vocabulary
    python run.py score           S5: bias and intensity (cook: on news's scale)
    python run.py s5_deliver      S5: s5_axes, s5_bias, s5_intensity, s5_score_rows, s5_vocabulary, s5_word_scores
    python run.py frames          S6: news design B / cook design A, final model (train only), profiles
    python run.py predict         S6: the final model's scores, marks and explanations for valid and test (Plan F)
    python run.py compare         S6: design C and the halves comparison (after both datasets; not in all)

Run news first: cook's S5 uses news's vocabulary, word scores and corpus mean. The cut-offs come
from tools/cutoffs/fit_cutoffs.py (on cook's labels.csv), only when the models or codebook change.
Each step's own command is python -m steps.<step>.run (see each step's README.md).
Output: output/<dataset>/ (or NBD_DATA/<dataset>/).

Options:
    --config FILE      settings file (default: config.yaml in this folder)
    --dataset NAME     news (default) or cook
    --limit N          cap, llm_labels: ask about at most N new articles (a quick trial)
"""
import sys

from common.runner import main
from steps.s1_collect import run_load
from steps.s2_preprocess import run_clean, run_segment
from steps.s2_preprocess import run_deliver as s2_deliver
from steps.s3_topics import run_cap
from steps.s3_topics import run_deliver as s3_deliver
from steps.s4_frames import run_llm_labels
from steps.s4_frames import run_deliver as s4_deliver
from steps.s5_microframe import run_embed, run_score
from steps.s5_microframe import run_deliver as s5_deliver
from steps.s6_frame_model import run_compare, run_frames, run_predict

PARTS = {
    "load": lambda cfg, limit: run_load(cfg),
    "clean": lambda cfg, limit: run_clean(cfg),
    "segment": lambda cfg, limit: run_segment(cfg),
    "s2_deliver": lambda cfg, limit: s2_deliver(cfg),
    "cap": lambda cfg, limit: run_cap(cfg, limit=limit),
    "s3_deliver": lambda cfg, limit: s3_deliver(cfg),
    "llm_labels": lambda cfg, limit: run_llm_labels(cfg, limit=limit),
    "s4_deliver": lambda cfg, limit: s4_deliver(cfg),
    "embed": lambda cfg, limit: run_embed(cfg),
    "score": lambda cfg, limit: run_score(cfg),
    "s5_deliver": lambda cfg, limit: s5_deliver(cfg),
    "frames": lambda cfg, limit: run_frames(cfg),
    "predict": lambda cfg, limit: run_predict(cfg),
    "compare": lambda cfg, limit: run_compare(cfg),
}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__, default=[p for p in PARTS if p != "compare"]))

"""S4：Cook et al. 標注資料集經過同一套處理（output/s4/cook/，需先跑 S5），以及語言模型的框架標籤（output/s4/llm_labels/，需先跑 S3）。

    python -m steps.s4_frames.run cook
    python -m steps.s4_frames.run llm_labels [--limit N]
    python -m steps.s4_frames.run deliver           交付檔 s4_frames_llm_v<版本>.jsonl（D-021）"""
import sys

from common.runner import main
from steps.s4_frames import run_cook, run_deliver, run_llm_labels

PARTS = {"cook": lambda cfg, limit: run_cook(cfg), "llm_labels": lambda cfg, limit: run_llm_labels(cfg, limit=limit),
         "deliver": lambda cfg, limit: run_deliver(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__))

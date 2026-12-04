"""S4：語言模型的框架標籤（output/<資料集>/s4/llm_labels/），與交付檔。

    python -m steps.s4_frames.run llm_labels [--limit N] [--dataset cook]
    python -m steps.s4_frames.run deliver [--dataset cook]   s4_frames_llm_v<版本>.jsonl（D-022）；
                                                              cook 另寫 s4_gold（兩位標注者，Plan D）
cut-off 由 tools/cutoffs/fit_cutoffs.py 擬合（cook 的 labels.csv），S4 讀 steps/s4_frames/resources/cutoffs/。"""
import sys

from common.runner import main
from steps.s4_frames import run_deliver, run_llm_labels

PARTS = {"llm_labels": lambda cfg, limit: run_llm_labels(cfg, limit=limit),
         "deliver": lambda cfg, limit: run_deliver(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__))

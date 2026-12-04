"""S3：主題分類（output/<dataset>/s3/）。

    python -m steps.s3_topics.run cap [--limit N]   兩個模型的 CAP 主要議題（vLLM，D-020）
    python -m steps.s3_topics.run deliver           交付檔 s3_topics_v<版本>.jsonl 與給 S4 的 topics.csv
    python -m steps.s3_topics.run topics [--limit N]  原型：每篇一個主題（LM Studio）"""
import sys

from common.runner import main
from steps.s3_topics import run_cap, run_deliver, run_topics

PARTS = {"cap": lambda cfg, limit: run_cap(cfg, limit=limit), "deliver": lambda cfg, limit: run_deliver(cfg),
         "topics": lambda cfg, limit: run_topics(cfg, limit=limit)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__, default=["cap", "deliver"]))

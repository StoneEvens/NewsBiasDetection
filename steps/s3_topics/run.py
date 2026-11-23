"""S3：每篇文章一個主題（本機語言模型，LM Studio；output/s3/）。

    python -m steps.s3_topics.run [--limit N]"""
import sys

from common.runner import main
from steps.s3_topics import run_topics

PARTS = {"topics": lambda cfg, limit: run_topics(cfg, limit=limit)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__))

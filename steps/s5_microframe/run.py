"""S5：詞彙與向量（output/s5/embed/，需要 GPU），每篇文章每條軸的 bias 與 intensity（output/s5/score/）。

    python -m steps.s5_microframe.run [embed] [score]"""
import sys

from common.runner import main
from steps.s5_microframe import run_embed, run_score

PARTS = {"embed": lambda cfg, limit: run_embed(cfg), "score": lambda cfg, limit: run_score(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__))

"""S5：詞彙與向量（output/<dataset>/s5/embed/，需要 GPU），每篇文章每條軸的 bias 與 intensity（output/<dataset>/s5/score/）。

    python -m steps.s5_microframe.run [embed] [score]
    python -m steps.s5_microframe.run deliver     交付檔 s5_axes、s5_bias、s5_intensity、s5_score_rows（D-023）"""
import sys

from common.runner import main
from steps.s5_microframe import run_deliver, run_embed, run_score

PARTS = {"embed": lambda cfg, limit: run_embed(cfg), "score": lambda cfg, limit: run_score(cfg),
         "deliver": lambda cfg, limit: run_deliver(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__, default=["embed", "score"]))

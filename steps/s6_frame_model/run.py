"""S6：框架 essence、加權投影、評估設計 A 與 B、最終模型與解釋（output/s6/）。

    python -m steps.s6_frame_model.run"""
import sys

from common.runner import main
from steps.s6_frame_model import run_frames

PARTS = {"frames": lambda cfg, limit: run_frames(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__))

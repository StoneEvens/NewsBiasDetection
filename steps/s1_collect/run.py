"""S1：從新聞蒐集工具的資料庫取樣（output/<dataset>/s1/）。

    python -m steps.s1_collect.run"""
import sys

from common.runner import main
from steps.s1_collect import run_load

PARTS = {"load": lambda cfg, limit: run_load(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__))

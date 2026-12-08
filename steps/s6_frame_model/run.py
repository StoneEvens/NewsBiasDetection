"""S6：框架 essence、加權投影、評估、最終模型與解釋（output/<資料集>/s6/；Plan D）。

    python -m steps.s6_frame_model.run frames                  news：設計 B、ours 模型、我們文章的樣貌
    python -m steps.s6_frame_model.run frames --dataset cook   cook：設計 A、與兩位標注者比較、學習曲線、
                                                               cook_coders 模型、Cook 文章的樣貌與人工檢查表
    python -m steps.s6_frame_model.run predict                 frames 之後：最終模型（只用 train 學）對 valid、test
                                                               的判斷、機率與解釋（s6_predictions、s6_contributions；Plan F）
    python -m steps.s6_frame_model.run compare                 兩個資料集都跑完後：設計 C、halves 比較、
                                                               各資料集與合併的 d（output/news/s6/compare/）"""
import sys

from common.runner import main
from steps.s6_frame_model import run_compare, run_frames, run_predict

PARTS = {"frames": lambda cfg, limit: run_frames(cfg), "compare": lambda cfg, limit: run_compare(cfg),
         "predict": lambda cfg, limit: run_predict(cfg)}

if __name__ == "__main__":
    sys.exit(main(PARTS, __doc__, default=["frames"]))

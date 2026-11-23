"""S5 建立 microframe：詞彙、詞向量與語意軸向量（Qwen3-Embedding），每篇文章在每條軸上的 bias 與 intensity

負責人：棨翔
公開介面：其他步驟只能 import 這個檔案列出的名稱，不要 import 本資料夾的其他模組。

文章分數的儲存格式沿用原型（提議 D-009）：output/s5/score/ 的 bias.npy、intensity.npy
（文章 × 軸，列順序同 docs.csv）與 word_scores.npy（詞 × 軸）；語意軸定義是 CSV（steps/s5_microframe/resources/axes/）。
"""
from __future__ import annotations

from steps.s5_microframe.axes import load_axes, pole_words
from steps.s5_microframe.embed import load_vectors, run_embed
from steps.s5_microframe.score import bias_intensity, run_score
from steps.s5_microframe.vocab import read_word_list, word_filter


def load_scores(article_ids=None, axis_ids=None, feature: str | None = None,
                axes_version: int | None = None):
    """文章 microframe 分數的統一讀取介面（協作規範 S5）。目前 S6 直接讀 output/s5/score/；
    這個函式待 S5 格式提議定案後實作。"""
    raise NotImplementedError("待 S5 格式提議定案（見 decisions/）後實作")


__all__ = ["load_axes", "pole_words", "load_vectors", "run_embed", "run_score", "bias_intensity",
           "read_word_list", "word_filter", "load_scores"]

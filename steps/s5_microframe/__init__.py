"""S5 建立 microframe：詞彙、詞向量與語意軸向量（Qwen3-Embedding），每篇文章在每條軸上的 bias 與 intensity

負責人：棨翔
公開介面：其他步驟只能 import 這個檔案列出的名稱，不要 import 本資料夾的其他模組。

交付檔（提議 D-023，沿用 D-009 的矩陣格式）：s5_axes_v<版本>.csv（語意軸定義）、s5_bias_v<版本>.npy、
s5_intensity_v<版本>.npy（文章 × 軸，float32）、s5_score_rows_v<版本>.csv（列索引：article_id），
以及詞層級的 s5_vocabulary_v<版本>.txt、s5_word_scores_v<版本>.npy（Plan C；讀取用 load_words()）。
管線內部仍是 output/<dataset>/s5/score/ 的 bias.npy、intensity.npy、docs.csv（S6 原型直接讀）。
"""
from __future__ import annotations

from steps.s5_microframe.axes import load_axes, pole_words
from steps.s5_microframe.embed import load_vectors, run_embed
from steps.s5_microframe.score import bias_intensity, run_score
from steps.s5_microframe.vocab import read_word_list, word_filter
from steps.s5_microframe.deliver import run_deliver


def load_scores(article_ids=None, axis_ids=None, feature: str | None = None,
                axes_version: int | None = None, dataset: str | None = None):
    """文章 microframe 分數（協作規範 S5，D-023）。只讀需要的列與欄（矩陣用 mmap 開啟）。

    article_ids、axis_ids：要的文章與軸（None = 全部；順序依傳入的順序，不存在的會報錯）。
    feature："bias" 或 "intensity"；None = 兩者。axes_version：交付檔版本（s5_*_v<版本>），None = 最新版。
    回傳 dict：article_ids、axis_ids（list）、axes_version（語意軸表版本字串），
    以及 "bias"、"intensity"（numpy 陣列，列 = article_ids，欄 = axis_ids，float32）。"""
    import numpy as np
    import pandas as pd

    from common.paths import data_path, latest_version

    v = axes_version if axes_version is not None else latest_version("s5", "axes", "csv", dataset=dataset)
    axes = pd.read_csv(data_path("s5", "axes", v, "csv", dataset=dataset), dtype=str, encoding="utf-8")
    rows = pd.read_csv(data_path("s5", "score_rows", v, "csv", dataset=dataset), dtype={"article_id": str}, encoding="utf-8")
    col_of = {a: i for i, a in enumerate(axes["axis_id"])}
    row_of = {a: i for i, a in enumerate(rows["article_id"])}
    aids = list(rows["article_id"]) if article_ids is None else list(article_ids)
    xids = list(axes["axis_id"]) if axis_ids is None else list(axis_ids)
    bad = [a for a in aids if a not in row_of] + [x for x in xids if x not in col_of]
    if bad:
        raise KeyError(f"not in the S5 deliverable v{v}: {bad[:5]}")
    r = np.array([row_of[a] for a in aids], dtype=np.int64)
    c = np.array([col_of[x] for x in xids], dtype=np.int64)
    feats = ["bias", "intensity"] if feature is None else [feature]
    out = {"article_ids": aids, "axis_ids": xids, "axes_version": axes["axes_version"].iat[0]}
    for f in feats:
        if f not in ("bias", "intensity"):
            raise ValueError("feature must be bias or intensity")
        M = np.load(data_path("s5", f, v, "npy", dataset=dataset), mmap_mode="r")
        out[f] = np.asarray(M[np.ix_(r, c)])
    return out


def load_axis_table(axes_version: int | None = None, dataset: str | None = None):
    """s5_axes 交付檔（pandas DataFrame，順序即分數矩陣的欄），另加 left、right（= pole_neg、pole_pos），
    給需要兩端詞的步驟用（S6；Plan D）。"""
    import pandas as pd

    from common.paths import data_path, latest_version

    v = axes_version if axes_version is not None else latest_version("s5", "axes", "csv", dataset=dataset)
    axes = pd.read_csv(data_path("s5", "axes", v, "csv", dataset=dataset), dtype=str, encoding="utf-8").fillna("")
    return axes.assign(left=axes["pole_neg"], right=axes["pole_pos"])


def load_words(axes_version: int | None = None, dataset: str | None = None):
    """詞層級的 S5 交付檔（Plan C）：s5_vocabulary 與 s5_word_scores。
    回傳 dict：vocabulary（list，列順序）、axis_ids（list，欄順序，同 s5_axes）、
    word_scores（詞 × 軸，float32，mmap 開啟）。"""
    import numpy as np
    import pandas as pd

    from common.paths import data_path, latest_version

    v = axes_version if axes_version is not None else latest_version("s5", "axes", "csv", dataset=dataset)
    axes = pd.read_csv(data_path("s5", "axes", v, "csv", dataset=dataset), dtype=str, encoding="utf-8")
    vocab = data_path("s5", "vocabulary", v, "txt", dataset=dataset).read_text(encoding="utf-8").split("\n")[:-1]
    W = np.load(data_path("s5", "word_scores", v, "npy", dataset=dataset), mmap_mode="r")
    if W.shape != (len(vocab), len(axes)):
        raise ValueError(f"s5_word_scores_v{v} {W.shape} does not match vocabulary x axes ({len(vocab)} x {len(axes)})")
    return {"vocabulary": vocab, "axis_ids": list(axes["axis_id"]), "word_scores": W}


__all__ = ["load_axes", "pole_words", "load_vectors", "run_embed", "run_score", "bias_intensity",
           "read_word_list", "word_filter", "load_scores", "load_words", "load_axis_table", "run_deliver"]

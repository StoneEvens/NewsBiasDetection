"""Stage 7 part A: the negation check on made-up word vectors (python -m pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.axis_preparation import negation_check as NC  # noqa: E402


def _world(seed=0, dim=60, n_words=300, form=2.0):
    """Words with random meanings; each negated form = its word's meaning flipped a little plus a
    strong shared "negated form" direction (dimension 0). Concepts on dimensions 1 and 2:
    安全 (+1) / 危險 (-1) and 平等 (+2) / 歧視 (-2)."""
    rng = np.random.default_rng(seed)
    e = np.eye(dim)
    vec = {}
    base = [f"詞{i:03d}" for i in range(n_words)]
    for w in base:
        v = rng.normal(size=dim) * 0.3
        v[0] = 0
        vec[w] = v
    for w, d, sgn in (("安全", 1, 1), ("危險", 1, -1), ("平等", 2, 1), ("歧視", 2, -1)):
        vec[w] = sgn * 1.5 * e[d] + rng.normal(size=dim) * 0.2
        vec[w][0] = 0
    for w in base[:120] + ["安全", "平等"]:
        vec["不" + w] = -0.3 * vec[w] + form * e[0] + rng.normal(size=dim) * 0.2
    vec["危險性"] = -1.4 * e[1] + rng.normal(size=dim) * 0.2
    vec["不法"] = form * e[0] - 0.5 * e[2] + rng.normal(size=dim) * 0.2
    vocab = sorted(vec)
    W = NC.unit(np.vstack([vec[w] for w in vocab]))

    def get(words):
        return NC.unit(np.vstack([vec[w] for w in words]))
    cand = pd.DataFrame([
        {"axis_id": "secure|insecure", "left": "安全", "right": "不安全", "negation": "True", "stage": "kept"},
        {"axis_id": "equal|unequal", "left": "平等", "right": "不平等", "negation": "True", "stage": "kept"},
        {"axis_id": "safe|danger", "left": "安全", "right": "危險", "negation": "False", "stage": "kept"},
        {"axis_id": "equal|discriminate", "left": "平等", "right": "歧視", "negation": "False", "stage": "kept"}])
    return vocab, W, get, cand


def test_pairs_and_prefixes():
    pairs = NC.find_pairs(["安全", "不安全", "收入", "沒有收入", "沒收入", "有", "沒有", "不"], ["沒有", "不", "沒"])
    assert ("安全", "不安全", "不") in pairs and ("收入", "沒有收入", "沒有") in pairs and ("收入", "沒收入", "沒") in pairs
    assert not any(b == "沒有" for _, b, _ in pairs)                  # 有 is one character: not a pair
    assert all(len(a) >= 2 for a, _, _ in pairs)
    assert NC.negated_side("平等", "不平等", NC.PREFIXES) == 1 and NC.negated_side("不道德", "道德", NC.PREFIXES) == -1
    assert NC.negated_side("安全", "危險", NC.PREFIXES) == 0


def test_direction_is_found_and_cleaning_removes_it():
    vocab, W, get, cand = _world()
    pairs, dirs, axes, info = NC.check(vocab, W, get, cand, NC.PREFIXES)
    assert abs(dirs["n"][0]) > 0.9                                   # the planted form direction
    assert info["check_half_cos_to_n"]["mean"] > 0.4                 # pairs share the direction
    raw = axes[axes.version == "raw"].set_index("axis_id")
    c1 = axes[axes.version == "clean1"].set_index("axis_id")
    for aid in ("secure|insecure", "equal|unequal"):
        assert raw.at[aid, "neg_top50"] > 0.8                       # raw: the negated side is all 不 words
        assert c1.at[aid, "neg_top50"] < raw.at[aid, "neg_top50"] - 0.4
        assert abs(c1.at[aid, "cos_n"]) < 1e-6
        assert abs(c1.at[aid, "heldout_move"]) < abs(raw.at[aid, "heldout_move"]) / 3
        assert c1.at[aid, "own_move"] > 0                            # still points from 安全 toward 不安全
    assert "危險" in c1.at["secure|insecure", "words_negated"].split()   # the concept, not the form
    assert c1.at["secure|insecure", "antonym_axis"] == "safe|danger" and c1.at["secure|insecure", "r_antonym"] > 0.5
    assert c1.at["secure|insecure", "r_antonym"] > raw.at["secure|insecure", "r_antonym"]
    assert bool(c1.at["secure|insecure", "passes"]) and not bool(raw.at["secure|insecure", "passes"])


def test_review_sheet_has_one_row_per_axis():
    vocab, W, get, cand = _world(1)
    _, _, axes, _ = NC.check(vocab, W, get, cand, NC.PREFIXES)
    sheet = NC.review_sheet(axes)
    assert sorted(sheet["axis_id"]) == ["equal|unequal", "secure|insecure"]
    assert (sheet["ok"] == "").all() and {"words_negated_raw", "words_negated_clean1", "words_negated_clean3", "passes_clean3"} <= set(sheet.columns)

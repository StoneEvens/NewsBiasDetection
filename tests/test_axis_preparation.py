"""Axis preparation's selection rules (python -m pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.axis_preparation.axis_preparation import build_pool, commonness, greedy_groups, is_negation, read_candidates  # noqa: E402

NEG = ["未經", "沒有", "不", "非", "無", "未", "沒"]


def test_negation_pairs():
    assert is_negation("民主", "不民主", NEG)
    assert is_negation("非官方", "官方", NEG)
    assert is_negation("授權", "未經授權", NEG)
    assert is_negation("合法/合乎法律", "不合法", NEG)          # any synonym
    assert not is_negation("民主", "獨裁", NEG)
    assert not is_negation("成功", "失敗", NEG)


def test_pool_keeps_current_axes_and_skips_their_repeats():
    base = pd.DataFrame({"axis_id": ["illegal|legal", "a|b"], "left": ["非法/違法", "成功"], "right": ["合法", "失敗"],
                         "label_left": ["illegal", ""], "label_right": ["legal", ""]})
    cand = pd.DataFrame({"left": ["合法", "失敗", "正確", "正確"], "right": ["違法", "成功", "謬誤", "謬誤"]})
    pool = build_pool(cand, base)
    assert list(pool["source"]) == ["current", "current", "list"]          # 合法/違法 and 失敗/成功 are current
    assert pool.loc[2, "axis_id"] == "正確|謬誤" and len(pool) == 3        # exact repeat dropped


def test_greedy_groups_keep_in_order_and_respect_threshold():
    R = np.array([[1, .9, .2, .85],
                  [.9, 1, .3, .1],
                  [.2, .3, 1, .5],
                  [.85, .1, .5, 1]])
    kept, group = greedy_groups(R, [1, 0, 2, 3], 0.8)
    assert kept == [1, 2, 3]                       # 0 joins 1 (taken first); 3 is only .1 from 1
    assert list(group) == [1, 1, 2, 3]
    for i in kept:
        for j in kept:
            assert i == j or R[i, j] <= 0.8


def test_read_candidates_drops_empty_and_self_pairs(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("word_1,word_2\n好,壞\n高,\n大,大\n 長 ,短\n", encoding="utf-8")
    d = read_candidates(f)
    assert list(zip(d["left"], d["right"])) == [("好", "壞"), ("長", "短")]


def test_commonness_is_the_rarer_pole():
    pool = pd.DataFrame({"left": ["合法/合乎法律", "成功"], "right": ["違法", "鎩羽"]})
    arts = {"合法": 50, "合乎法律": 2, "違法": 30, "成功": 400}
    assert commonness(pool, arts) == [30, 0]          # best synonym per pole; 鎩羽 not in vocabulary


# ---------------------------------------------------------------- hand decisions (22 Nov) ----
def test_greedy_groups_always_keep_protected_axes():
    R = np.array([[1, .9, .2],
                  [.9, 1, .3],
                  [.2, .3, 1]])
    prot = np.array([True, True, False])
    kept, group = greedy_groups(R, [0, 1, 2], 0.8, prot)
    assert kept == [0, 1, 2] and list(group) == [0, 1, 2]       # 1 is .9 from 0 but confirmed
    kept, group = greedy_groups(R, [0, 1, 2], 0.8, np.array([True, False, False]))
    assert kept == [0, 2] and list(group) == [0, 0, 2]          # unconfirmed 1 joins confirmed 0


def _decisions(tmp_path, rows):
    f = tmp_path / "d.csv"
    pd.DataFrame(rows, columns=["axis_id", "left", "right", "decision", "note"]).to_csv(f, index=False)
    return f


def test_read_decisions_checks_values_and_skips_blanks(tmp_path):
    from tools.axis_preparation.axis_preparation import read_decisions
    d = read_decisions(_decisions(tmp_path, [["a|b", "a", "b", "Frame", ""], ["c|d", "c", "d", "", ""],
                                             ["e|f", "e", "f", "drop", "archaic"]]))
    assert list(d["axis_id"]) == ["a|b", "e|f"] and list(d["decision"]) == ["frame", "drop"]
    with pytest.raises(ValueError, match="frame, description or drop"):
        read_decisions(_decisions(tmp_path, [["a|b", "a", "b", "keep", ""]]))
    assert read_decisions(tmp_path / "missing.csv").empty


def test_merge_decisions_newer_replaces_older():
    from tools.axis_preparation.axis_preparation import merge_decisions, DECISION_COLS
    old = pd.DataFrame([["a|b", "a", "b", "frame", ""], ["c|d", "c", "d", "description", ""]], columns=DECISION_COLS)
    new = pd.DataFrame([["c|d", "c", "d", "drop", "dup"]], columns=DECISION_COLS)
    m = merge_decisions(old, new).set_index("axis_id")["decision"]
    assert m["a|b"] == "frame" and m["c|d"] == "drop" and len(m) == 2


def test_add_decided_matches_by_id_or_poles_and_adds_hand_axes():
    from tools.axis_preparation.axis_preparation import add_decided, DECISION_COLS
    pool = pd.DataFrame({"axis_id": ["illegal|legal", "成功|失敗"], "left": ["非法/違法", "成功"],
                         "right": ["合法", "失敗"], "label_left": "", "label_right": "", "source": ["current", "list"]})
    dec = pd.DataFrame([["illegal|legal", "非法/違法", "合法", "frame", ""],
                        ["失敗|成功", "失敗", "成功", "description", ""],      # same poles, other order
                        ["和平|戰爭", "和平", "戰爭", "frame", ""],            # not in the pool: added
                        ["好|壞", "好", "壞", "drop", ""]], columns=DECISION_COLS)   # dropped, not in pool: ignored
    out = add_decided(pool, dec)
    assert list(out["decision"]) == ["frame", "description", "frame"]
    assert list(out["source"]) == ["current", "list", "hand"] and out.loc[2, "axis_id"] == "和平|戰爭"


def test_confirm_and_write_sets(tmp_path):
    from tools.axis_preparation.axis_preparation import confirm, write_sets
    from common.config import Config
    (tmp_path / "axes.csv").write_text("axis_id,left,right,label_left,label_right\nillegal|legal,非法,合法,illegal,legal\n",
                                       encoding="utf-8")
    cfg = Config({"axis_preparation": {"base_axes": "axes.csv", "decisions_file": "dec.csv",
                                       "frame_file": "frame.csv", "description_file": "desc.csv"}}, tmp_path)
    first = _decisions(tmp_path, [["illegal|legal", "非法", "合法", "frame", ""], ["和平|戰爭", "和平", "戰爭", "description", ""],
                                  ["好|壞", "好", "壞", "", ""]])
    confirm(cfg, str(first))
    second = tmp_path / "second.csv"
    pd.DataFrame([["和平|戰爭", "和平", "戰爭", "frame", "promoted"]],
                 columns=["axis_id", "left", "right", "decision", "note"]).to_csv(second, index=False)
    m = confirm(cfg, str(second))
    assert len(m) == 2 and set(m["decision"]) == {"frame"}
    paths = write_sets(cfg)
    f = pd.read_csv(paths["frame_file"])
    assert list(f["axis_id"]) == ["illegal|legal", "和平|戰爭"] and f.loc[0, "label_left"] == "illegal"
    assert len(pd.read_csv(paths["description_file"])) == 2

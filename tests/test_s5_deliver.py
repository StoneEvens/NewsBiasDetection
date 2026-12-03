"""S5 (D-023): axis definitions, sources and load_scores()."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.contracts import validate  # noqa: E402
from steps.s5_microframe.deliver import build_axes  # noqa: E402


def test_axes_rows_match_contract_and_sources():
    axes = pd.DataFrame({"axis_id": ["戒嚴|解嚴", "危險|安全", "甲|乙"], "left": ["戒嚴", "危險", "甲"],
                         "right": ["解嚴", "安全/保障", "乙"], "label_left": ["", "danger", ""],
                         "label_right": ["", "safety", ""]})
    wordnet = pd.DataFrame({"axis_id": ["危險|安全"], "left": ["危險"], "right": ["安全"]})
    moe = {frozenset(("戒嚴", "解嚴")), frozenset(("危險", "保障"))}
    rows = build_axes(axes, "axes_test-12345678", wordnet, moe, {"戒嚴|解嚴"}, {"危險|安全"})
    assert validate("s5_axes", rows) == []
    assert [r["source"] for r in rows] == ["moe_antonyms", "moe_antonyms;frameaxis_wordnet", "unknown"]
    assert rows[1]["pole_neg"] == "危險" and rows[1]["pole_pos"] == "安全/保障"
    assert [r["in_frame_set"] for r in rows] == [True, False, False]
    assert [r["in_top1000"] for r in rows] == [False, True, False]
    assert all(r["included"] is True and r["axes_version"] == "axes_test-12345678" for r in rows)
    assert rows[1]["label_pos"] == "safety" and rows[0]["label_neg"] is None


def test_load_scores_reads_selected_rows_and_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("NBD_DATA", str(tmp_path))
    from common.paths import data_path
    from steps.s5_microframe import load_scores
    B = np.arange(12, dtype=np.float32).reshape(3, 4)
    data_path("s5", "axes", 1, "csv").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"axis_id": list("abcd"), "axes_version": "v-x"}).to_csv(data_path("s5", "axes", 1, "csv"), index=False)
    pd.DataFrame({"row": range(3), "article_id": ["p", "q", "r"]}).to_csv(data_path("s5", "score_rows", 1, "csv"), index=False)
    np.save(data_path("s5", "bias", 1, "npy"), B)
    np.save(data_path("s5", "intensity", 1, "npy"), -B)
    out = load_scores(article_ids=["r", "p"], axis_ids=["d", "b"], feature="bias")
    assert out["axes_version"] == "v-x" and "intensity" not in out
    assert out["bias"].tolist() == [[11.0, 9.0], [3.0, 1.0]]
    both = load_scores()
    assert both["bias"].shape == (3, 4) and (both["intensity"] == -B).all()


def test_check_reads_csv_types(tmp_path):
    from common.check import load
    p = tmp_path / "a.csv"
    p.write_text("axis_id,pole_neg,pole_pos,source,included,n\nx|y,x,y,moe_antonyms,True,3\n", encoding="utf-8")
    r = load(p)[0]
    assert r["included"] is True and r["n"] == 3 and r["axis_id"] == "x|y"
    assert validate("s5_axes", load(p)) == []


def test_load_words(tmp_path, monkeypatch):   # Plan C: word-level S5 files
    monkeypatch.setenv("NBD_DATA", str(tmp_path))
    import pytest
    from common.paths import data_path
    from steps.s5_microframe import load_words
    data_path("s5", "axes", 1, "csv").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"axis_id": ["a", "b"], "axes_version": "v-x"}).to_csv(data_path("s5", "axes", 1, "csv"), index=False)
    data_path("s5", "vocabulary", 1, "txt").write_text("經濟\n安全\n政府\n", encoding="utf-8")
    np.save(data_path("s5", "word_scores", 1, "npy"), np.ones((3, 2), dtype=np.float32))
    w = load_words()
    assert w["vocabulary"] == ["經濟", "安全", "政府"] and w["axis_ids"] == ["a", "b"] and w["word_scores"].shape == (3, 2)
    np.save(data_path("s5", "word_scores", 1, "npy"), np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        load_words()


def test_axes_version_ignores_line_endings(tmp_path):
    from steps.s5_microframe.deliver import axes_version
    a, b = tmp_path / "a" / "axes.csv", tmp_path / "b" / "axes.csv"
    a.parent.mkdir(), b.parent.mkdir()
    a.write_bytes(b"axis_id\nx|y\n")
    b.write_bytes(b"axis_id\r\nx|y\r\n")
    assert axes_version(a) == axes_version(b)

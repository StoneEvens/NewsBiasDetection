"""The axis files in steps/s5_microframe/resources/axes/ and the checks on them (python -m pytest tests)."""
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from steps.s5_microframe.axes import load_axes, pole_words  # noqa: E402


@pytest.mark.parametrize("path", sorted((PROJECT / "steps" / "s5_microframe" / "resources" / "axes").glob("*.csv")), ids=lambda p: p.name)
def test_every_axis_file_is_valid(path):
    axes = load_axes(path)
    assert len(axes) > 0


def test_chinese_axes():
    axes = load_axes(PROJECT / "steps" / "s5_microframe" / "resources" / "axes" / "axes_zh.csv")
    assert len(axes) == 168
    row = axes.set_index("axis_id").loc["illegal|legal"]
    assert pole_words(row["left"]) == ["非法", "違法"] and pole_words(row["right"]) == ["合法"]


def test_problems_are_reported(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("axis_id,left,right\na|b,好,壞\na|b,高,低\nc|d,,低\ne|f,大,大\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        load_axes(bad)
    msg = str(e.value)
    assert "duplicate axis_id: a|b" in msg and "empty pole" in msg and "both poles" in msg


def test_missing_column(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("axis_id,left\na|b,好\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        load_axes(bad)

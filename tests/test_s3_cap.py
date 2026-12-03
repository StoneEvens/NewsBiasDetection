"""S3 (D-020): CAP answers parsed, and s3_topics built from two models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.contracts import check_against_s2, validate  # noqa: E402
from steps.s3_topics.cap import label_names, load_categories, parse  # noqa: E402
from steps.s3_topics.deliver import build_rows  # noqa: E402

CATS = load_categories(Path(__file__).resolve().parent.parent / "steps/s3_topics/resources/cap/categories.json")
NAMES = label_names(CATS)


def test_categories_and_names():
    # the codebook page lists 20 major topics (1-10, 12-21); 0 is added (no policy topic)
    assert len(CATS["codes"]) == 21 and "11" not in CATS["codes"] and "23" not in CATS["codes"] and "0" in CATS["codes"]
    assert NAMES[8] == "能源" and NAMES[12] == "法律與犯罪" and NAMES[0] == "無政策議題／其他"


def test_parse_takes_last_json_and_checks_codes():
    assert parse('```json\n{"labels": ["12"]}\n```', CATS["codes"]) == (["12"], True)
    thought = 'Format: {"labels": ["0"]} ... final: {"labels": ["3"]}'
    assert parse(thought, CATS["codes"]) == (["3"], True)
    assert parse('{"labels": ["11"]}', CATS["codes"])[1] is False        # not a code
    assert parse('{"labels": ["1", "2"]}', CATS["codes"])[1] is False    # one label only
    assert parse("", CATS["codes"]) == ([], False)


def test_build_rows_agree_and_contract():
    s2 = [{"article_id": f"ltn_{i:010d}"} for i in range(4)]
    gpt = {"ltn_0000000000": 8, "ltn_0000000001": 3, "ltn_0000000002": None, "ltn_0000000003": 0}
    gemma = {"ltn_0000000000": 8, "ltn_0000000001": 12, "ltn_0000000002": 5, "ltn_0000000003": 0}
    rows = build_rows(s2, {"qwen": gpt, "gemma": gemma}, NAMES)
    assert rows[1]["cap_code_qwen"] == 3 and rows[1]["cap_code_gemma"] == 12
    assert [r["cap_code"] for r in rows] == [8, None, None, 0]
    assert [r["cap_label"] for r in rows] == ["能源", None, None, "無政策議題／其他"]
    assert [r["agree"] for r in rows] == [True, False, False, True]
    assert all(r["in_scope"] is True and r["analysis_value"] is None for r in rows)
    assert validate("s3_topics", rows) == [] and check_against_s2(rows, s2) == []


def test_model_fields_follow_the_config():
    from common.models import config_keys, topic_codes, topic_keys
    import pytest
    assert config_keys({"models": [{"key": "qwen"}, {"key": "gemma"}]}, "cap") == ["qwen", "gemma"]
    with pytest.raises(ValueError):
        config_keys({"models": [{"model": "x"}, {"key": "gemma"}]}, "cap")
    with pytest.raises(ValueError):
        config_keys({"models": [{"key": "a"}]}, "cap")
    s2 = [{"article_id": "ltn_0000000000"}]
    rows = build_rows(s2, {"a": {"ltn_0000000000": 1}, "b": {"ltn_0000000000": 2}}, NAMES)
    assert topic_keys(rows[0]) == ["a", "b"] and topic_codes(rows[0]) == [1, 2]
    bad = [dict(rows[0], cap_code_c=3)]
    assert any("cap_code_" in e for e in validate("s3_topics", bad))

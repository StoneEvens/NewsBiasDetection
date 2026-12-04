"""共用層的測試：契約檢查、檔名規則、步驟之間只能透過公開介面互相呼叫。

    python -m pytest -q
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from common.contracts import check_against_s2, validate
from common.paths import data_path, latest_version
from steps.s7_eval import NODES

ROOT = Path(__file__).resolve().parent.parent


def s2_row(i, split="train", dup=None, outlet="ltn"):
    return {"article_id": f"{outlet}_{i:010d}", "url": f"https://x/{i}", "outlet": outlet,
            "camp": "green", "medium": "newspaper", "pub_day": "2026-03-02", "month": "2026-03",
            "section_raw": None, "title": "t", "text": "內文", "n_chars": 2,
            "tokens": ["內文"], "dup_group": dup, "split": split}


def make_s2(n=100):
    splits = ["train"] * 70 + ["valid"] * 20 + ["test"] * 10       # D-019
    return [s2_row(i, splits[i % 100]) for i in range(n)]


def test_s2_valid_passes():
    assert validate("s2_articles", make_s2()) == []


def test_s2_missing_field_and_bad_type():
    rows = make_s2()
    del rows[0]["split"]
    rows[1]["n_chars"] = "2"
    errs = validate("s2_articles", rows)
    assert any("缺少欄位 split" in e for e in errs)
    assert any("n_chars" in e for e in errs)


def test_s2_dup_group_across_splits():
    rows = make_s2()
    rows[0]["dup_group"] = rows[80]["dup_group"] = "dup_0001"   # train 與 valid
    assert any("跨 split" in e for e in validate("s2_articles", rows))


def test_s4_frame_codes():
    rows = [{"article_id": "a", "frames": [1, 16], "frames_all": [1, 16], "votes": None, "agreement": 1.0},
            {"article_id": "b", "frames": [1, 2, 3, 4], "frames_all": [1, 2, 3, 4], "votes": None, "agreement": 0.5}]
    errs = validate("s4_frames_llm", rows)
    assert len(errs) == 3            # 16 in frames and frames_all; 4 frames in frames (frames_all has no limit)


def test_s4_frame_names_and_null_votes():   # D-022
    rows = [{"article_id": "a", "frames": ["Economic", "Political"], "frames_all": ["Economic", "Political"],
             "votes": None, "agreement": None},
            {"article_id": "b", "frames": ["Economic", "Morality", "Political"],
             "frames_all": ["Economic", "Morality", "Political", "Public_opinion"], "votes": None, "agreement": None}]
    assert validate("s4_frames_llm", rows) == []
    rows[0]["frames"] = ["Economy"]
    assert len(validate("s4_frames_llm", rows)) == 1


def test_gold_needs_two_annotators():
    rows = [{"article_id": "a", "annotator": "A1", "frames": [4], "final_frames": [4]}]
    assert any("少於 2 位" in e for e in validate("s4_gold", rows))


def test_bool_is_not_int():
    rows = [{"article_id": "a", "cap_code_gpt": True, "cap_code_gemma": 1, "cap_code": 1,
             "cap_label": "x", "agree": True, "in_scope": False, "analysis_value": None}]
    assert any("cap_code_" in e for e in validate("s3_topics", rows))
    rows[0]["cap_code"] = True
    assert any("cap_code" in e for e in validate("s3_topics", rows))


def test_against_s2():
    s2 = make_s2(3)
    assert check_against_s2([{"article_id": r["article_id"]} for r in s2[:2]], s2)


def test_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("NBD_DATA", str(tmp_path))
    monkeypatch.delenv("NBD_DATASET", raising=False)
    p = data_path("s2", "articles", 3)
    assert p == tmp_path / "news" / "s2" / "s2_articles_v3.jsonl"          # news is the default dataset
    assert data_path("s2", "articles", 3, dataset="cook") == tmp_path / "cook" / "s2" / "s2_articles_v3.jsonl"
    monkeypatch.setenv("NBD_DATASET", "cook")
    assert data_path("s2", "articles", 3).parent == tmp_path / "cook" / "s2"
    monkeypatch.setenv("NBD_DATASET", "news")
    with pytest.raises(ValueError):
        data_path("s2", "articles", 1, dataset="other")
    p.parent.mkdir(parents=True)
    for v in (1, 3, 2):
        data_path("s2", "articles", v).write_text("")
    assert latest_version("s2", "articles") == 3
    with pytest.raises(ValueError):
        data_path("step2", "articles", 1)


def test_e1_runs():
    metrics = NODES["E1"](make_s2())
    assert metrics[0].metric == "dup_rate"


def test_steps_only_use_public_api():
    """步驟之間只能 import 對方的套件（__init__.py），不能 import 對方內部模組。"""
    pat = re.compile(r"^\s*(?:from|import)\s+steps\.(s\d_\w+)\.(\w+)", re.M)
    bad = []
    for py in (ROOT / "steps").rglob("*.py"):
        me = py.relative_to(ROOT / "steps").parts[0]
        for other, sub in pat.findall(py.read_text(encoding="utf-8")):
            if other != me:
                bad.append(f"{py.relative_to(ROOT)} -> steps.{other}.{sub}")
    assert not bad, "跨步驟 import 內部模組：\n" + "\n".join(bad)


def test_s4_votes_two_model_keys():   # Plan C: keys from the config, the same in every row
    from common.frames import FRAME_NAMES
    v = {f: 0 for f in FRAME_NAMES}
    row = {"article_id": "a", "frames": [], "frames_all": [], "agreement": None,
           "votes": {"qwen": dict(v), "gemma": dict(v)}}
    assert validate("s4_frames_llm", [row]) == []
    assert validate("s4_frames_llm", [dict(row, votes={"qwen": dict(v)})])
    assert validate("s4_frames_llm", [row, dict(row, article_id="b", votes={"gpt": dict(v), "gemma": dict(v)})])
    assert validate("s4_frames_llm", [dict(row, votes={"qwen": dict(v, Economic=4), "gemma": dict(v)})])


def test_outlet_and_split_share_checks_are_for_news_only():   # Plan D
    s2 = make_s2(10)
    for r in s2:
        r["outlet"] = "ntd"                              # a Cook outlet, not ours
    errs_news = validate("s2_articles", s2, dataset="news")
    assert any("outlet" in e for e in errs_news)
    assert validate("s2_articles", s2, dataset="cook") == []


def test_gold_frame_count_limit_is_for_news_only():   # Plan D: Cook's coders mark up to 7
    four = ["Economic", "Morality", "Political", "Public_opinion"]
    rows = [{"article_id": "a", "annotator": who, "frames": four, "final_frames": four} for who in ("c1", "c2")]
    assert any("超過 3 個" in e for e in validate("s4_gold", rows, dataset="news"))
    assert validate("s4_gold", rows, dataset="cook") == []

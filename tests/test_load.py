"""S1 (load) on the fake database (python -m pytest tests)."""
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FETCHER = PROJECT / "tools" / "news_collection"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

import make_fake_db  # noqa: E402
from common.config import load_config, read_jsonl_gz  # noqa: E402
from steps.s1_collect.load import run_load  # noqa: E402

pytestmark = pytest.mark.skipif(not (FETCHER / "report.py").exists(),
                                reason="tools/news_collection is missing")


@pytest.fixture
def cfg(tmp_path):
    db = tmp_path / "fake.sqlite"
    make_fake_db.build(db)
    conf = {"fetcher": {"dir": str(FETCHER), "database": str(db)},
            "output_dir": str(tmp_path / "output"), "load": {"months": None}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_selection_and_filters(cfg):
    articles, summary = run_load(cfg)
    kept = articles.groupby(["outlet", "month"]).size().to_dict()
    assert kept == make_fake_db.EXPECTED_KEPT
    # the right run per outlet and month: R2 completed cna in 2026-01, so R1's cna is ignored
    runs = summary.set_index(["outlet", "month"])["run_id"].to_dict()
    assert runs[("cna", "2026-01")] == "R2" and runs[("ltn", "2026-01")] == "R1"
    assert set(articles.loc[articles["doc_id"].str.contains("/R1/"), "outlet"]) == {"ltn"}
    dropped = {k: int(summary[f"dropped_{k}"].sum()) for k in make_fake_db.EXPECTED_DROPPED}
    assert dropped == make_fake_db.EXPECTED_DROPPED


def test_output_files(cfg):
    articles, _ = run_load(cfg)
    out = cfg.step_dir("load")
    records = list(read_jsonl_gz(out / "articles.jsonl.gz"))
    assert len(records) == len(articles) == sum(make_fake_db.EXPECTED_KEPT.values())
    assert {"doc_id", "outlet", "month", "pub_day", "section", "title", "text"} <= set(records[0])
    meta = pd.read_csv(out / "articles_meta.csv", encoding="utf-8-sig")
    assert len(meta) == len(records) and "text" not in meta.columns
    summary = pd.read_csv(out / "summary.csv", encoding="utf-8-sig")
    assert summary["kept"].sum() == len(records)
    assert (summary["sampled"] == summary["kept"] + summary.filter(like="dropped_").sum(axis=1)).all()


def test_one_month_only(cfg):
    cfg["load"]["months"] = "2026-02"
    articles, _ = run_load(cfg)
    assert set(articles["month"]) == {"2026-02"} and len(articles) == 5


def test_cap_per_month_keeps_full_months_and_is_nested():
    import pandas as pd
    from steps.s1_collect.load import cap_per_month
    rows = [{"doc_id": f"u{m}{o}{i}", "outlet": o, "month": m, "pub_day": f"{m}-01"}
            for m in ("2026-01", "2026-02") for o in ("a", "b", "c") for i in range(20)]
    arts = pd.DataFrame(rows)
    c7 = cap_per_month(arts, 7, ["2026-01"], 42)
    per = c7.groupby(["month", "outlet"]).size()
    assert per.loc["2026-01"].tolist() == [20, 20, 20]            # January whole
    assert per.loc["2026-02"].tolist() == [3, 2, 2]               # 7 = 3 + 2 + 2
    c13 = cap_per_month(arts, 13, ["2026-01"], 42)
    assert set(c7["doc_id"]) <= set(c13["doc_id"])                # nested
    assert cap_per_month(arts, None) is arts

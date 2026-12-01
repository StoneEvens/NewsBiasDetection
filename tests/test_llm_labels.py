"""S4 (llm_labels) with fake language models (python -m pytest tests)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, write_jsonl_gz  # noqa: E402
import steps.s3_topics.topics as topics_mod  # noqa: E402
from steps.s4_frames.llm_labels import (FakeModel, f1, fit_share_cutoffs, load_definitions, parse, prompt,  # noqa: E402
                                 run_llm_labels, sample_ours, settings, vote)

DEFS = PROJECT / "steps" / "s4_frames" / "resources" / "frames" / "frame_definitions.tsv"
FRAMES = ["Economic", "Political", "Morality"]
rng = np.random.default_rng(1)


def test_definitions_and_prompt():
    d = load_definitions(DEFS)
    assert len(d) == 14 and (d["definition_zh"] != "").all()
    p = prompt(d, "標題", "內文" * 2000, 1500)
    assert len(p.split("內文開頭：")[1]) == 1500


def test_parse_reads_all_strengths():
    codes = ["Economic", "Public_opinion"]
    assert parse('<think>x</think>{"economic": 2, "Public opinion": "3"}', codes) == {"Economic": 2,
                                                                                     "Public_opinion": 3}
    with pytest.raises(ValueError):
        parse('{"Economic": 1}', codes)
    # near-misspellings are matched (InternLM3), clearly different names are not
    assert parse('{"Eeconomic": 1, "Public_opinon": 2}', codes) == {"Economic": 1, "Public_opinion": 2}
    with pytest.raises(ValueError):
        parse('{"Ecology": 1, "Public_opinion": 2}', codes)


def test_sample_is_equal_per_outlet():
    docs = pd.DataFrame({"doc_id": range(100), "outlet": ["a"] * 50 + ["b"] * 30 + ["c"] * 20})
    assert sorted(sample_ours(docs, 31, 0)["outlet"].value_counts().tolist()) == [10, 10, 11]
    small, big = sample_ours(docs, 31, 0, base=31), sample_ours(docs, 61, 0, base=31)
    assert set(small["doc_id"]) <= set(big["doc_id"]) and len(big) == 61
    assert sorted(big["outlet"].value_counts().tolist()) == [20, 20, 21]


def test_vote_is_majority_and_keeps_the_mean():
    a = np.array([[3, 0, 2]], dtype=float)
    b = np.array([[2, 1, 0]], dtype=float)
    c = np.array([[0, 2, 1]], dtype=float)
    present, mean = vote({"a": a, "b": b, "c": c}, 2)
    assert present.tolist() == [[1, 0, 0]] and np.allclose(mean, [[5 / 3, 1, 1]])
    present, _ = vote({"a": a, "b": np.full((1, 3), np.nan)}, 2)
    assert np.isnan(present).all()
    present, _ = vote({"a": a, "b": b, "c": c}, 2, cut=[5, 3, 4])      # totals 5, 3, 3
    assert present.tolist() == [[1, 1, 0]]


def test_share_cutoffs_match_the_coders_share():
    total = np.array([[0, 6], [1, 5], [2, 4], [3, 3], [4, 2], [5, 1], [6, 0], [6, 0], [6, 0], [6, 0]])
    Y = np.zeros((10, 2), int)
    Y[:4, 0] = 1                 # 40%: total >= 6 marks 4 of 10
    Y[:2, 1] = 1                 # 20%: total >= 4 marks 3, >= 5 marks 2
    assert fit_share_cutoffs(total, Y, 2).tolist() == [6, 5]
    Y[:, 1] = 0
    Y[:5, 1] = 1                 # 50%: >= 1 marks 6 of 10, >= 2 marks 5 -> 2; ties go to the lower total
    assert fit_share_cutoffs(total, Y, 2)[1] == 2
    assert f1(np.array([[1, 0]]), np.array([[1, 1]])) == pytest.approx(2 / 3)


def test_settings_fall_back_to_the_topics_section():
    s = settings({"topics": {"model": "q"}, "llm_labels": {"chars": 900}})
    assert s["models"] == [{"model": "q", "think": False, "note": "", "vote": True, "send_reasoning": True, "concurrency": 3,
                            "source": "q|think_off"}]
    assert s["chars"] == 900
    with pytest.raises(ValueError):
        settings({"llm_labels": {"models": [{"model": "a"}, {"model": "a", "think": False}]}})


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(topics_mod, "RETRY_WAIT", (0, 0))
    monkeypatch.setattr(topics_mod, "STAGGER", 0)
    defs = load_definitions(DEFS)
    defs[defs["frame"].isin(FRAMES)].to_csv(tmp_path / "defs.tsv", sep="\t", index=False)
    conf = {"output_dir": str(tmp_path / "output"),
            "llm_labels": {"backend": "fake", "definitions_file": str(tmp_path / "defs.tsv"),
                           "dataset_file": str(tmp_path / "dataset.csv"), "sample_size": 30,
                           "concurrency": 2, "check_per_frame": 2,
                           "vote": "majority",
                           "models": [{"model": "m1", "think": True}, {"model": "m2"}, {"model": "shy3"}]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")
    nc = 40
    Y = np.zeros((nc, 3), dtype=int)
    Y[:15, 0] = 1
    Y[10:25, 1] = 1
    Y[::4, 2] = 1
    titles = [" ".join(f for f, y in zip(FRAMES, row) if y) or "nothing" for row in Y]
    titles[0] = "FAIL Economic"
    ids = [f"c{i}" for i in range(nc)]
    cook = c.step_dir("cook")
    pd.DataFrame({"doc_id": ids}).to_csv(cook / "docs.csv", index=False)
    pd.DataFrame(Y, columns=FRAMES).assign(doc_id=ids)[["doc_id"] + FRAMES].to_csv(cook / "labels.csv", index=False)
    write_jsonl_gz(cook / "articles.jsonl.gz", [{"doc_id": d, "outlet": "x", "title": t, "text": "內文"}
                                                for d, t in zip(ids, titles)])
    # coder 2 misses every Morality label
    final = [",".join(f for f, y in zip(FRAMES, row) if y) for row in Y]
    c2 = [",".join(f for f, y in zip(FRAMES, row) if y and f != "Morality") for row in Y]
    pd.DataFrame({"web_link": ids, "dataset_splits": ["train"] * 30 + ["test"] * 10,
                  "annotator_1": final, "annotator_2": c2, "frames": final}).to_csv(
        tmp_path / "dataset.csv", index=False)
    no = 60
    oid = [f"o{i}" for i in range(no)]
    outlets = ["a", "b", "c"] * 20
    Yo = (rng.random((no, 3)) < 0.4).astype(int)
    pd.DataFrame({"doc_id": oid, "outlet": outlets}).to_csv(c.step_dir("score") / "docs.csv", index=False)
    write_jsonl_gz(c.step_dir("clean") / "articles.jsonl.gz",
                   [{"doc_id": d, "outlet": o, "title": " ".join(f for f, y in zip(FRAMES, row) if y) or "none",
                     "text": "內文"} for d, o, row in zip(oid, outlets, Yo)])
    pd.DataFrame({"set": ["cook"] * nc + ["ours"] * no, "doc_id": ids + oid,
                  "topic": "t", "group": "economy"}).to_csv(c.step_dir("topics") / "topics.csv", index=False)
    return c


def test_step_end_to_end(cfg):
    fakes = {s: FakeModel(s.split("|")[0]) for s in ("m1|think_on", "m2|think_off", "shy3|think_off")}
    info = run_llm_labels(cfg, clients=fakes)
    out = cfg.step_dir("llm_labels")
    assert info["failed"] == 3                                    # the FAIL title, once per model
    lab = pd.read_csv(out / "labels_cook.csv")
    assert len(lab) == 120 and set(lab["model"]) == {"m1", "m2", "shy3"}
    assert lab[lab.model == "m1"]["think"].all() and not lab[lab.model == "m2"]["think"].any()
    v = pd.read_csv(out / "vote_cook.csv")
    assert v["Economic"].isna().sum() == 1 and "mean_Economic" in v.columns
    b = pd.read_csv(out / "benchmark.csv")
    assert set(b["split"]) == {"all", "train_dev", "test"}
    assert b[(b.split == "test") & (b.frame == "ALL")]["articles"].dropna().max() == 10
    b = b[b.split == "all"].set_index(["source", "frame"])
    assert b.at[("m2|think_off", "ALL"), "f1_at_3"] == 1
    assert b.at[("m1|think_on", "Economic"), "auc"] == 1 and b.at[("m1|think_on", "ALL"), "f1"] == 1
    assert b.at[("m1|think_on", "Morality"), "f1_vs_coder2"] == 0       # coder 2 never marks it
    assert b.at[("vote (majority)", "ALL"), "f1"] == 1                  # shy3 is outvoted
    assert b.at[("shy3|think_off", "ALL"), "recall"] < 1
    assert b.at[("coder 1 vs coder 2", "ALL"), "f1"] < 1
    ov = pd.read_csv(out / "error_overlap.csv")
    assert len(ov) == 6
    chk = pd.read_csv(out / "check_sample.csv")
    assert chk.groupby("frame").size().max() == 2
    # rerun: everything comes from the cache; a new model only asks for itself
    calls = {k: m.calls for k, m in fakes.items()}
    run_llm_labels(cfg, clients=fakes)
    assert {k: m.calls for k, m in fakes.items()} == {k: v + 3 for k, v in calls.items()}   # only the failure (3 tries)
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["models"] == list(fakes)


def test_note_is_its_own_source_outside_the_vote(cfg):
    cfg["llm_labels"]["sets"] = ["cook"]
    cfg["llm_labels"]["notes"] = {"topic_note": "框架不是主題。"}
    cfg["llm_labels"]["models"] = [{"model": "m1"}, {"model": "m2"}, {"model": "m2", "note": "topic_note", "vote": False}]
    seen = []

    class Spy(FakeModel):
        def __call__(self, user, codes):
            seen.append(user)
            return super().__call__(user, codes)
    fakes = {"m1|think_off": FakeModel("m1"), "m2|think_off": FakeModel("m2"), "m2|think_off|topic_note": Spy("m2")}
    run_llm_labels(cfg, clients=fakes)
    out = cfg.step_dir("llm_labels")
    assert seen and all(u.startswith("框架不是主題。\n\n以下是") for u in seen)
    lab = pd.read_csv(out / "labels_cook.csv", keep_default_na=False)
    assert (lab["note"] == "topic_note").sum() == 40
    assert (pd.read_csv(out / "vote_cook.csv")["n_models"] == 2).all()
    assert "m2|think_off|topic_note" in set(pd.read_csv(out / "benchmark.csv")["source"])
    with pytest.raises(ValueError):
        settings({"llm_labels": {"models": [{"model": "a", "note": "missing"}]}})


def test_mean_vote_with_share_cutoffs(cfg):
    cfg["llm_labels"].update(vote="mean", cutoff="share", models=[{"model": "m2"}, {"model": "shy3"}])
    fakes = {"m2|think_off": FakeModel("m2"), "shy3|think_off": FakeModel("shy3")}
    info = run_llm_labels(cfg, clients=fakes)
    out = cfg.step_dir("llm_labels")
    cut = pd.read_csv(out / "cutoffs.csv")
    assert set(cut["frame"]) == set(FRAMES) and len(cut) == 3 and cut["total_at"].between(1, 6).all()
    assert (cut["fitted_on"] == 29).all() and (cut["models"] == "m2|think_off + shy3|think_off").all()
    assert info["vote"] == "vote (mean, share cut-offs)" and set(info["cutoffs"]) == set(FRAMES)
    b = pd.read_csv(out / "benchmark.csv")
    row = b[(b.split == "test") & (b.source == "vote (mean, share cut-offs)") & (b.frame == "ALL")].iloc[0]
    assert row["f1"] == 1
    # without the Cook set the saved cut-offs are used; for other models they are refused
    cfg["llm_labels"]["sets"] = ["ours"]
    run_llm_labels(cfg, clients=fakes)
    v = pd.read_csv(out / "vote_ours.csv")
    assert set(v["Economic"].dropna()) <= {0, 1} and (v["n_models"] == 2).all()
    cfg["llm_labels"]["models"] = [{"model": "m2"}]
    with pytest.raises(RuntimeError):
        run_llm_labels(cfg, clients={"m2|think_off": FakeModel("m2")})
    # one fixed cut-off: mean >= 1.5 with two models is a total of 3
    cfg["llm_labels"].update(sets=["cook"], cutoff="fixed", mean_at=1.5, models=[{"model": "m2"}, {"model": "shy3"}])
    info = run_llm_labels(cfg, clients=fakes)
    assert set(info["cutoffs"].values()) == {3} and info["vote"] == "vote (mean >= 1.5)"


def test_sample_by_month_prefers_labelled_and_grows():
    import pandas as pd
    from steps.s4_frames.llm_labels import sample_by_month
    rows = [{"doc_id": f"{m}-{o}-{i}", "outlet": o, "month": m}
            for m in ("2026-01", "2026-02") for o in ("a", "b") for i in range(10)]
    docs = pd.DataFrame(rows)
    prefer = ["2026-01-a-7", "2026-01-b-3", "2026-01-b-9"]
    s4 = sample_by_month(docs, 4, 42, prefer)
    assert s4.groupby(["month", "outlet"]).size().tolist() == [2, 2, 2, 2]
    assert set(prefer) <= set(s4["doc_id"])                       # labelled ones first
    s6 = sample_by_month(docs, 6, 42, prefer)
    assert set(s4["doc_id"]) <= set(s6["doc_id"])                 # nested: growing keeps the rest
    assert len(sample_by_month(docs, 50, 42)) == 40               # never more than a month has


def test_per_month_all_and_reasoning_effort_pass_through():
    # D-020: "all" means every article S5 scored; a number keeps the monthly sample
    assert settings({"topics": {"model": "q"}, "llm_labels": {"per_month": "all"}})["per_month"] == "all"
    assert settings({"topics": {"model": "q"}, "llm_labels": {"per_month": 500}})["per_month"] == 500
    s = settings({"llm_labels": {"models": [{"model": "openai/gpt-oss-20b", "think": True,
                                             "reasoning_effort": "low"}]}})
    assert s["models"][0]["reasoning_effort"] == "low"


def test_offline_model_uses_cache_only():
    from steps.s4_frames.llm_labels import CacheOnly, make_client
    s = settings({"topics": {"model": "q"}, "llm_labels": {"models": [{"model": "a", "offline": True}]}})
    c = make_client(s, s["models"][0])
    assert isinstance(c, CacheOnly)
    with pytest.raises(RuntimeError):
        c("prompt", [])


def test_deliver_top3_by_strength_and_all():   # D-021
    from common.frames import FRAME_NAMES
    from steps.s4_frames.deliver import build_rows
    row = {"doc_id": "u1", **{f: 0.0 for f in FRAME_NAMES}, **{f"mean_{f}": 0.0 for f in FRAME_NAMES}}
    for f, m in [("Economic", 2.0), ("Political", 3.0), ("Morality", 2.5), ("Public_opinion", 2.0)]:
        row[f], row[f"mean_{f}"] = 1.0, m
    gap = {**row, "doc_id": "u2", "Economic": np.nan}
    rows, no_vote = build_rows(pd.DataFrame([row, gap]), {"u1": "ltn_a", "u2": "ltn_b"})
    assert no_vote == 1 and len(rows) == 1 and rows[0]["votes"] is None
    st = {"u1": {"gpt": {f: 2 for f in FRAME_NAMES}, "gemma": {f: 1 for f in FRAME_NAMES}}}
    rows2, _ = build_rows(pd.DataFrame([row, gap]), {"u1": "ltn_a", "u2": "ltn_b"}, st)
    assert rows2[0]["votes"]["gemma"]["Economic"] == 1 and len(rows2[0]["votes"]["gpt"]) == 14
    assert rows[0]["frames"] == ["Political", "Morality", "Economic"]          # ties: FRAME_KEYS order
    assert rows[0]["frames_all"] == ["Political", "Morality", "Economic", "Public_opinion"]
    assert rows[0]["votes"] is None and rows[0]["agreement"] is None

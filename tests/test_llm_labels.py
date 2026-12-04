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

from common.config import load_config  # noqa: E402
import steps.s3_topics.topics as topics_mod  # noqa: E402
from steps.s4_frames.llm_labels import (FakeModel, f1, load_definitions, parse, prompt,  # noqa: E402
                                 run_llm_labels, sample_ours, settings, vote)
sys.path.insert(0, str(PROJECT / "tools" / "cutoffs"))
from fit_cutoffs import fit as fit_cutoffs, fit_share_cutoffs  # noqa: E402

DEFS = PROJECT / "steps" / "s4_frames" / "resources" / "frames" / "frame_definitions.tsv"
FRAMES = ["Economic", "Political", "Morality"]
rng = np.random.default_rng(1)



def use_models(conf, voters, extra=()):
    """S4 votes with S3's two models (cap.models, D-024): the first two voters go there (their
    S4-only settings in llm_labels.model_options), the rest into llm_labels.extra_models (vote:
    true); `extra` adds models outside the vote. conf: a config or a plain dict."""
    voters = [dict(v) for v in voters]
    lab = conf.setdefault("llm_labels", {})
    lab.pop("models", None)
    conf["cap"] = {"models": [{"key": f"k{i}", "model": v.pop("model"), "backend": "lmstudio"}
                              for i, v in enumerate(voters[:2])]}
    lab["model_options"] = {f"k{i}": v for i, v in enumerate(voters[:2]) if v}
    lab["extra_models"] = [dict(v, vote=True) for v in voters[2:]] + [dict(e) for e in extra]
    return conf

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


def test_settings_take_the_voting_models_from_cap():   # D-021, D-024
    s = settings(use_models({"topics": {"model": "q"}, "llm_labels": {"chars": 900}},
                            [{"model": "q"}, {"model": "g", "think": True}]))
    assert [(m["key"], m["source"], m["vote"], m["api"], m["concurrency"]) for m in s["models"]] == \
        [("k0", "q|think_off", True, "native", 3), ("k1", "g|think_on", True, "native", 3)]
    assert s["chars"] == 900
    with pytest.raises(ValueError):                 # the old list is refused, with a pointer
        settings({"llm_labels": {"models": [{"model": "a"}]}})
    with pytest.raises(ValueError):                 # S3 must declare exactly two models
        settings({"cap": {"models": [{"key": "a", "model": "a"}]}})
    with pytest.raises(ValueError):                 # the same model twice with the same settings
        settings(use_models({}, [{"model": "a"}, {"model": "b"}], extra=[{"model": "a"}]))
    vllm = settings({"cap": {"models": [{"key": "gptoss", "model": "openai/gpt-oss-20b", "reasoning": "low",
                                         "base_url": "http://x:8011/v1"},
                                        {"key": "gemma", "model": "g", "reasoning": "none"}]},
                     "llm_labels": {"model_options": {"gptoss": {"think": True}}}})["models"]
    assert vllm[0]["api"] == "openai" and vllm[0]["reasoning_effort"] == "low" and vllm[0]["think"] is True
    assert vllm[0]["base_url"] == "http://x:8011/v1" and "reasoning_effort" not in vllm[1]


class Datasets(dict):
    """The same settings loaded for both datasets (Plan D); edits go to both."""

    def update_labels(self, **kw):
        for c in self.values():
            c["llm_labels"].update(kw)

    def models(self, voters, extra=()):
        for c in self.values():
            use_models(c, voters, extra)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(topics_mod, "RETRY_WAIT", (0, 0))
    monkeypatch.setattr(topics_mod, "STAGGER", 0)
    defs = load_definitions(DEFS)
    defs[defs["frame"].isin(FRAMES)].to_csv(tmp_path / "defs.tsv", sep="\t", index=False)
    conf = {"output_dir": str(tmp_path / "output"),
            "llm_labels": {"backend": "fake", "definitions_file": str(tmp_path / "defs.tsv"),
                           "dataset_file": str(tmp_path / "dataset.csv"), "sample_size": 30,
                           "concurrency": 2, "check_per_frame": 2, "vote": "majority",
                           "cutoffs_file": str(tmp_path / "cutoffs.csv")}}
    use_models(conf, [{"model": "m1", "think": True}, {"model": "m2"}, {"model": "shy3"}])
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    monkeypatch.setenv("NBD_DATA", str(tmp_path / "output"))
    from common.io import write_jsonl
    from common.paths import data_path
    # cook: 40 articles; the title names the frames the fake models find; coder 2 misses every Morality label
    nc = 40
    Y = np.zeros((nc, 3), dtype=int)
    Y[:15, 0] = 1
    Y[10:25, 1] = 1
    Y[::4, 2] = 1
    titles = [" ".join(f for f, y in zip(FRAMES, row) if y) or "nothing" for row in Y]
    titles[0] = "FAIL Economic"
    ids = [f"c{i}" for i in range(nc)]
    final = [",".join(f for f, y in zip(FRAMES, row) if y) for row in Y]
    c2 = [",".join(f for f, y in zip(FRAMES, row) if y and f != "Morality") for row in Y]
    split = ["train"] * 30 + ["test"] * 10
    pd.DataFrame({"web_link": ids, "dataset_splits": split, "annotator_1": final, "annotator_2": c2,
                  "frames": final}).to_csv(tmp_path / "dataset.csv", index=False)
    s2 = data_path("s2", "articles", 1, dataset="cook")
    s2.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(s2, [{"article_id": f"x_{d}", "url": d, "outlet": "x", "month": "2023-06", "title": t, "text": "內文",
                      "split": sp} for d, t, sp in zip(ids, titles, split)])
    # news: 60 articles
    no = 60
    oid = [f"o{i}" for i in range(no)]
    outlets = ["a", "b", "c"] * 20
    Yo = (rng.random((no, 3)) < 0.4).astype(int)
    s2 = data_path("s2", "articles", 2, dataset="news")
    s2.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(s2, [{"article_id": f"{o}_{d}", "url": d, "outlet": o, "month": "2026-01", "split": "train",
                      "title": " ".join(f for f, y in zip(FRAMES, row) if y) or "none", "text": "內文"}
                     for d, o, row in zip(oid, outlets, Yo)])
    return Datasets(cook=load_config(tmp_path / "config.yaml", dataset="cook"),
                    news=load_config(tmp_path / "config.yaml", dataset="news"))


def run(c, clients):
    """run_llm_labels on c's dataset (load_* follow NBD_DATASET, as --dataset sets it)."""
    import os
    os.environ["NBD_DATASET"] = c.dataset
    try:
        return run_llm_labels(c, clients=clients)
    finally:
        os.environ.pop("NBD_DATASET", None)


def test_step_end_to_end(cfg):
    fakes = {s: FakeModel(s.split("|")[0]) for s in ("m1|think_on", "m2|think_off", "shy3|think_off")}
    cook = cfg["cook"]
    info = run(cook, fakes)
    out = cook.step_dir("llm_labels")
    assert out.parts[-3] == "cook"                                # output/cook/s4/llm_labels
    assert info["failed"] == 3                                    # the FAIL title, once per model
    lab = pd.read_csv(out / "labels.csv")
    assert len(lab) == 120 and set(lab["model"]) == {"m1", "m2", "shy3"}
    assert lab[lab.model == "m1"]["think"].all() and not lab[lab.model == "m2"]["think"].any()
    v = pd.read_csv(out / "vote.csv")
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
    assert len(pd.read_csv(out / "error_overlap.csv")) == 6
    assert not (out / "check_sample.csv").exists()                # the hand check is for news
    # rerun: everything comes from the cache; only the failure is asked again (3 tries)
    calls = {k: m.calls for k, m in fakes.items()}
    run(cook, fakes)
    assert {k: m.calls for k, m in fakes.items()} == {k: v + 3 for k, v in calls.items()}
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["models"] == list(fakes) and info["dataset"] == "cook"
    # news: its own folder, the hand check, no benchmark
    run(cfg["news"], fakes)
    nout = cfg["news"].step_dir("llm_labels")
    assert len(pd.read_csv(nout / "labels.csv")) == 90               # sample_size 30, three models
    assert pd.read_csv(nout / "check_sample.csv").groupby("frame").size().max() == 2
    assert not (nout / "benchmark.csv").exists()


def test_note_is_its_own_source_outside_the_vote(cfg):
    cfg.update_labels(notes={"topic_note": "框架不是主題。"})
    cfg.models([{"model": "m1"}, {"model": "m2"}], extra=[{"model": "m2", "note": "topic_note"}])
    seen = []

    class Spy(FakeModel):
        def __call__(self, user, codes):
            seen.append(user)
            return super().__call__(user, codes)
    fakes = {"m1|think_off": FakeModel("m1"), "m2|think_off": FakeModel("m2"), "m2|think_off|topic_note": Spy("m2")}
    run(cfg["cook"], fakes)
    out = cfg["cook"].step_dir("llm_labels")
    assert seen and all(u.startswith("框架不是主題。\n\n以下是") for u in seen)
    lab = pd.read_csv(out / "labels.csv", keep_default_na=False)
    assert (lab["note"] == "topic_note").sum() == 40
    assert (pd.read_csv(out / "vote.csv")["n_models"] == 2).all()
    assert "m2|think_off|topic_note" in set(pd.read_csv(out / "benchmark.csv")["source"])
    with pytest.raises(ValueError):
        settings(use_models({}, [{"model": "a", "note": "missing"}, {"model": "b"}]))
    with pytest.raises(ValueError):                              # the old per-set list is refused
        settings({**use_models({}, [{"model": "a"}, {"model": "b"}]), "llm_labels": {"sets": ["cook"]}})


def test_mean_vote_with_share_cutoffs_from_the_tool(cfg, tmp_path):   # Plan D
    cfg.update_labels(vote="mean", cutoff="share")
    cfg.models([{"model": "m2"}, {"model": "shy3"}])
    fakes = {"m2|think_off": FakeModel("m2"), "shy3|think_off": FakeModel("shy3")}
    # no cut-off file yet: cook writes labels.csv and leaves the vote out; news refuses
    info = run(cfg["cook"], fakes)
    out = cfg["cook"].step_dir("llm_labels")
    assert (out / "labels.csv").exists() and not (out / "vote.csv").exists() and "cutoffs" not in info
    with pytest.raises(RuntimeError):
        run(cfg["news"], fakes)
    # the tool fits them from cook's labels.csv and the coders (train + dev)
    from steps.s4_frames.llm_labels import source_name
    ans = pd.read_csv(out / "labels.csv")
    ans["source"] = [source_name(m, bool(t), "") for m, t in zip(ans["model"], ans["think"])]
    ds = pd.read_csv(tmp_path / "dataset.csv", dtype=str, keep_default_na=False).set_index("web_link")
    final = ds["frames"].map(lambda v: [f for f in v.split(",") if f])
    codes = list(load_definitions(tmp_path / "defs.tsv")["frame"])      # the codebook's order, as S4
    cut = fit_cutoffs(ans, ["m2|think_off", "shy3|think_off"], codes, final, ds["dataset_splits"])
    assert set(cut["frame"]) == set(FRAMES) and len(cut) == 3 and cut["total_at"].between(1, 6).all()
    assert (cut["fitted_on"] == 29).all() and (cut["models"] == "m2|think_off + shy3|think_off").all()
    cut.to_csv(tmp_path / "cutoffs.csv", index=False)
    info = run(cfg["cook"], fakes)
    assert info["vote"] == "vote (mean, share cut-offs)" and set(info["cutoffs"]) == set(FRAMES)
    b = pd.read_csv(out / "benchmark.csv")
    row = b[(b.split == "test") & (b.source == "vote (mean, share cut-offs)") & (b.frame == "ALL")].iloc[0]
    assert row["f1"] == 1
    # news reads the same file; for other models it is refused
    run(cfg["news"], fakes)
    v = pd.read_csv(cfg["news"].step_dir("llm_labels") / "vote.csv")
    assert set(v["Economic"].dropna()) <= {0, 1} and (v["n_models"] == 2).all()
    cfg.models([{"model": "m1"}, {"model": "shy3"}])
    with pytest.raises(RuntimeError):
        run(cfg["news"], {"m1|think_off": FakeModel("m1"), "shy3|think_off": FakeModel("shy3")})
    # one fixed cut-off: mean >= 1.5 with two models is a total of 3 (no file needed)
    cfg.update_labels(cutoff="fixed", mean_at=1.5)
    cfg.models([{"model": "m2"}, {"model": "shy3"}])
    info = run(cfg["cook"], fakes)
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
    # D-021: "all" means every article S5 scored; a number keeps the monthly sample
    two = {"cap": {"models": [{"key": "a", "model": "a"}, {"key": "b", "model": "b"}]}}
    assert settings({**two, "llm_labels": {"per_month": "all"}})["per_month"] == "all"
    assert settings({**two, "llm_labels": {"per_month": 500}})["per_month"] == 500
    s = settings(use_models({}, [{"model": "openai/gpt-oss-20b", "think": True, "reasoning_effort": "low"},
                                 {"model": "g"}]))
    assert s["models"][0]["reasoning_effort"] == "low"


def test_offline_model_uses_cache_only():
    from steps.s4_frames.llm_labels import CacheOnly, make_client
    s = settings(use_models({"topics": {"model": "q"}}, [{"model": "a", "offline": True}, {"model": "b"}]))
    c = make_client(s, s["models"][0])
    assert isinstance(c, CacheOnly)
    with pytest.raises(RuntimeError):
        c("prompt", [])


def test_deliver_top3_by_strength_and_all():   # D-022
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


def test_deliver_model_keys_from_config():   # Plan C
    from steps.s4_frames.deliver import voting_models
    cfg = {"cap": {"models": [{"key": "qwen", "model": "qwen/qwen3.5-9b"}, {"key": "gemma", "model": "google/gemma-4-e4b"}]}}
    assert voting_models(cfg) == {"qwen/qwen3.5-9b": "qwen", "google/gemma-4-e4b": "gemma"}
    with pytest.raises(ValueError):
        voting_models({"cap": {"models": [{"model": "a"}, {"key": "b", "model": "b"}]}})

"""S3 (topics) with a fake language model (python -m pytest tests)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, write_jsonl_gz  # noqa: E402
import steps.s3_topics.topics as topics_mod  # noqa: E402
from steps.s3_topics.topics import FakeModel, load_groups, load_topics, parse, prompt, run_topics, schema  # noqa: E402

TOPICS = PROJECT / "steps" / "s3_topics" / "resources" / "topics" / "topics.tsv"


def test_shipped_list_and_tie_break_rules():
    topics = load_topics(TOPICS)
    ids = [t for t, _ in topics]
    assert ids[:4] == ["politics", "defence_military", "cross_strait", "international"] and ids[-1] == "other"
    assert len(ids) == 20
    groups = load_groups(TOPICS)
    assert set(groups.values()) == {"politics", "cross_strait", "international", "economy", "society_law", "health",
                                    "science_environment", "culture_religion_education", "disasters_accidents",
                                    "sports", "entertainment_lifestyle", "other"}
    assert groups["weather"] == "science_environment" and groups["transport_infrastructure"] == "economy"
    p = prompt(topics, "標題 outletname", "內文 outletname 開頭" * 200, 50)
    assert "outletname" not in p and "中國與其他國家的關係不屬此類" in p and "美國與台灣的關係" in p
    assert "\tpolitics" not in p                                   # groups are not shown to the model
    assert p.split("內文開頭：")[1] == ("內文  開頭" * 200).replace("  ", " ")[:50]
    assert schema(ids)["json_schema"]["schema"]["properties"]["topic"]["enum"] == ids


def test_abbreviated_topics_are_resolved_only_when_clear():
    ids = [t for t, _ in load_topics(TOPICS)]
    assert parse('{"topic": "crime"}', ids) == {"topic": "crime_justice"}
    assert parse('{"topic": "energy"}', ids) == {"topic": "environment_energy"}
    with pytest.raises(ValueError):
        parse('{"topic": "education_lifestyle"}', ids)      # two topics: unclear


def test_parse_strips_thinking_and_checks_the_topic():
    ids = ["politics", "other"]
    assert parse('<think>hmm</think>{"topic": "politics"}', ids) == {"topic": "politics"}
    with pytest.raises(ValueError):
        parse('{"topic": "sports"}', ids)


OURS = [("cna", "政治", "politics 立法院"), ("cna", "政治", "cross_strait 國防"), ("ltn", "兩岸", "cross_strait 共軍"),
        ("ltn", "體育", "sports 棒球"), ("udn", "生活", "health 流感"), ("udn", "社會", "FAIL society")]
COOK = [("ntd", "international 俄烏"), ("voa", "health 疫苗"), ("xinhua", "religion 宗教")]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(topics_mod, "RETRY_WAIT", (0, 0))
    monkeypatch.setattr(topics_mod, "STAGGER", 0)
    conf = {"output_dir": str(tmp_path / "output"),
            "topics": {"backend": "fake", "file": str(TOPICS),
                       "section_map_file": str(PROJECT / "steps" / "s3_topics" / "resources" / "topics" / "section_map.tsv"),
                       "check_per_topic": 1}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf, allow_unicode=True), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")
    write_jsonl_gz(c.step_dir("clean") / "articles.jsonl.gz",
                   [{"doc_id": f"d{i}", "outlet": o, "section": s, "title": t, "text": "內文"}
                    for i, (o, s, t) in enumerate(OURS)])
    cook = c.step_dir("cook")
    write_jsonl_gz(cook / "articles.jsonl.gz",
                   [{"doc_id": f"c{i}", "outlet": o, "title": t, "text": "內文"} for i, (o, t) in enumerate(COOK)])
    pd.DataFrame({"doc_id": ["c0", "c1", "c2"], "Economic": [1, 0, 0], "Health_and_safety": [0, 1, 0],
                  "Morality": [0, 0, 1]}).to_csv(cook / "labels.csv", index=False)
    pd.DataFrame({"doc_id": ["c0", "c1", "c2"]}).to_csv(cook / "docs.csv", index=False)
    return c


def test_labels_both_sets_and_checks(cfg):
    m = FakeModel()
    df = run_topics(cfg, m)
    assert m.calls == 8 + 3                      # 8 answered, the failing one asked three times
    t = df.set_index("doc_id")["topic"]
    assert t["d0"] == "politics" and t["d2"] == "cross_strait" and t["c2"] == "religion"
    assert df.set_index("doc_id").loc["c2", "group"] == "culture_religion_education"
    assert t["d5"] == ""                         # failed, listed in failures.csv
    out = cfg.step_dir("topics")
    assert list(pd.read_csv(out / "failures.csv")["doc_id"]) == ["d5"]
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    # subject sections scored: 政治 x2 (1 agrees), 體育 (agrees); 兩岸 is a place section (shown,
    # not scored), 生活 is mixed, 社會 failed
    assert info["section_articles_checked"] == 3 and info["section_agreement"] == 0.667
    assert info["place_section_articles_shown"] == 1
    assert info["politics_sections_labelled_cross_strait"] == 0.5
    fb = pd.read_csv(out / "frames_by_topic.csv").set_index("frame")
    assert fb.loc["Economic", "international"] == 1 and fb.loc["articles", "all"] == 3
    fg = pd.read_csv(out / "frames_by_group.csv").set_index("frame")
    assert fg.loc["Morality", "culture_religion_education"] == 1
    assert set(pd.read_csv(out / "summary_groups.csv")["group"]) >= {"politics", "culture_religion_education"}
    smp = pd.read_csv(out / "check_sample.csv")
    assert smp.groupby(["set", "topic"]).size().max() == 1 and "correct" in smp.columns


def test_cache_and_merge_need_no_new_answers(cfg):
    run_topics(cfg, FakeModel())
    m = FakeModel()
    run_topics(cfg, m)
    assert m.calls == 3                          # only the failed article is asked again (3 attempts)
    cfg["topics"]["merge"] = {"cross_strait": "politics"}
    m = FakeModel()
    df = run_topics(cfg, m).set_index("doc_id")
    assert m.calls == 3
    assert df.loc["d2", "topic"] == "politics" and df.loc["d2", "topic_model"] == "cross_strait"
    s = pd.read_csv(cfg.step_dir("topics") / "summary.csv")
    assert "cross_strait" not in set(s["topic"])


class _Resp:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data


def _native_model(answer, status=200):
    from steps.s3_topics.topics import LMStudio
    sent = {}

    class Req:
        @staticmethod
        def post(url, json=None, timeout=None):
            sent.update(url=url, body=json)
            return _Resp(status, answer)

    m = LMStudio.__new__(LMStudio)
    m.requests, m.model, m.max_tokens, m.think, m.timeout = Req, "qwen/qwen3.5-9b", 2000, False, 5
    m.api, m.context_length, m.root, m.base = "native", None, "http://localhost:1234", "http://localhost:1234/v1"
    m.stats = []
    return m, sent


def test_native_api_asks_with_thinking_off_and_reads_the_message():
    ans = {"output": [{"type": "reasoning", "content": "..."},
                      {"type": "message", "content": '{"topic": "sports"}'}],
           "stats": {"tokens_per_second": 50, "time_to_first_token_seconds": 0.2}}
    m, sent = _native_model(ans)
    d = parse(m("標題：x\n內文開頭：y", ["sports", "other"]), ["sports", "other"])
    assert d["topic"] == "sports"
    assert sent["url"] == "http://localhost:1234/api/v1/chat"
    assert sent["body"]["reasoning"] == "off" and sent["body"]["temperature"] == 0
    assert "JSON" in sent["body"]["input"] and "/no_think" not in sent["body"]["input"]
    assert "context_length" not in sent["body"] and m.stats[0]["tokens_per_second"] == 50


def test_native_api_errors_are_clear():
    m, _ = _native_model({"output": [{"type": "reasoning", "content": "..."}]})
    with pytest.raises(ValueError, match="only thought"):
        m("標題：x\n內文開頭：y", ["sports"])
    m, _ = _native_model({}, status=404)
    with pytest.raises(RuntimeError, match="0.4"):
        m("標題：x\n內文開頭：y", ["sports"])


class Stubborn(FakeModel):
    """Makes up a topic until told which ids are allowed."""

    def __call__(self, user, ids):
        self.calls += 1
        if "不是有效代碼" in user:
            return json.dumps({"topic": "education"})
        return json.dumps({"topic": "education_lifestyle"})


def test_made_up_topic_is_asked_again_with_the_allowed_ids(cfg):
    m = Stubborn()
    df = run_topics(cfg, m)
    assert (df["topic"] == "education").all() and m.calls == 2 * len(df)


def test_parallel_requests_give_the_same_labels(cfg):
    a = run_topics(cfg, FakeModel())
    cfg["topics"]["concurrency"] = 1
    import shutil
    shutil.rmtree(cfg.step_dir("topics"))
    b = run_topics(cfg, FakeModel())
    assert list(a["topic"]) == list(b["topic"])


def test_hand_check_marks_are_carried_over(cfg):
    cfg["topics"]["check_per_topic"] = 10                              # every article in the sample
    run_topics(cfg, FakeModel())
    path = cfg.step_dir("topics") / "check_sample.csv"
    smp = pd.read_csv(path, dtype=str, keep_default_na=False)
    smp["correct"] = "y"
    smp.loc[smp["doc_id"] == "d2", ["correct", "better_topic"]] = ["n", "politics"]
    smp.to_csv(path, index=False, encoding="utf-8-sig")
    cfg["topics"]["merge"] = {"cross_strait": "politics", "sports": "other"}   # labels change
    run_topics(cfg, FakeModel())
    new = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("doc_id")
    assert set(new.index) == set(smp["doc_id"])                       # same articles
    assert new.loc["d2", "correct"] == "y" and new.loc["d2", "label_changed"] == "yes"   # now as you said
    assert new.loc["d3", "correct"] == "" and new.loc["d3", "previous_topic"] == "sports"  # changed: re-check
    assert new.loc["d0", "correct"] == "y" and new.loc["d0", "label_changed"] == ""
    assert (cfg.step_dir("topics") / "check_sample_previous.csv").exists()


def test_pool_keeps_requests_open_and_refills_at_once(tmp_path):
    """A slow article must not hold up the others: while it runs, the other workers go on."""
    import threading
    import time as _t
    from steps.s3_topics.topics import label_all
    topics = load_topics(TOPICS)
    rows = [{"set": "ours", "doc_id": f"d{i}", "title": f"sports {i}", "text": ""} for i in range(9)]
    peak, now, lock = [0], [0], threading.Lock()

    def ask(user, ids):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        _t.sleep(0.3 if "sports 0" in user else 0.02)
        with lock:
            now[0] -= 1
        return '{"topic": "sports"}'

    t0 = _t.time()
    answers, failures = label_all(rows, topics, "fake", ask, tmp_path / "cache", 800, concurrency=3)
    assert all(a == {"topic": "sports"} for a in answers) and not failures
    assert peak[0] == 3 and _t.time() - t0 < 0.3 + 8 * 0.02 + 0.25   # others did not wait for the slow one


def test_marks_on_the_old_coarse_labels_carry_over_by_group(cfg):
    """A sample checked on the 12 old topics: marks stay where the new topic's group is the
    one you checked; a new label that matches your better_topic becomes correct."""
    run_topics(cfg, FakeModel())
    path = cfg.step_dir("topics") / "check_sample.csv"
    old = pd.DataFrame([
        # set, old topic, doc, correct, better_topic        new label (fake model)
        ("ours", "politics", "d0", "y", ""),                 # politics: same group, mark stays
        ("ours", "politics", "d2", "n", "cross_strait"),     # cross_strait: as you said -> y
        ("ours", "other", "d4", "n", "Health"),              # health: as you said (any case) -> y
        ("cook", "culture_religion_education", "c2", "y", ""),   # religion: same group, stays y
        ("cook", "health", "c0", "y", ""),                   # international: group changed -> cleared
    ], columns=["set", "topic", "doc_id", "correct", "better_topic"])
    for c in ("outlet", "section", "title", "text_start"):
        old[c] = ""
    old.to_csv(path, index=False, encoding="utf-8-sig")
    run_topics(cfg, FakeModel())
    new = pd.read_csv(path, dtype=str, keep_default_na=False)
    kept = new[new["label_changed"] != "new"].set_index("doc_id")
    assert list(kept.loc[["d0", "d2", "d4", "c2", "c0"], "correct"]) == ["y", "y", "y", "y", ""]
    assert kept.loc["c0", "label_changed"] == "yes" and kept.loc["c2", "label_changed"] == ""
    assert kept.loc["c2", "topic"] == "religion" and kept.loc["c2", "previous_topic"] == "culture_religion_education"
    assert (new["label_changed"] == "new").sum() > 0                  # topped up with unchecked topics


def test_engine_crash_pauses_everyone_until_lm_studio_is_back(tmp_path, monkeypatch):
    """Every open request fails at once and the model is missing for a while: one worker probes,
    the others wait, nothing is counted as failed, and every article gets its answer."""
    import threading
    import time as _t
    from steps.s3_topics.topics import label_all
    monkeypatch.setattr(topics_mod, "RECOVERY_POLL", 0.05)
    monkeypatch.setattr(topics_mod, "RETRY_WAIT", (0, 0))
    topics = load_topics(TOPICS)
    rows = [{"set": "ours", "doc_id": f"d{i}", "title": f"sports {i}", "text": ""} for i in range(12)]
    state = {"calls": 0, "down_until": None}
    lock = threading.Lock()

    def ask(user, ids):
        with lock:
            state["calls"] += 1
            if state["calls"] == 4:                       # the crash
                state["down_until"] = _t.time() + 0.3
            down = state["down_until"] and _t.time() < state["down_until"]
        if down:
            raise RuntimeError('LM Studio answered HTTP 400: {"error":"Model does not exist."}')
        return '{"topic": "sports"}'

    answers, failures = label_all(rows, topics, "fake", ask, tmp_path / "cache", 800, concurrency=4)
    assert not failures and all(a == {"topic": "sports"} for a in answers)

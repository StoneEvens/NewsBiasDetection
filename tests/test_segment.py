"""S2 (segment) with the whitespace backend, no GPU needed (python -m pytest tests)."""
import sys
from pathlib import Path

import pytest
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, read_jsonl_gz, write_jsonl_gz  # noqa: E402
from steps.s2_preprocess.segment import Segmenter, run_segment, tidy_tokens  # noqa: E402


# --------------------------------------------------------------------------- tidy-up ----
def test_placeholder_is_dropped():
    assert tidy_tokens(["據", "outletname", "報導"]) == (["據", "報導"], 1, 0)


def test_glued_placeholder_is_repaired():
    words, dropped, repaired = tidy_tokens(["/outletname", "outletname2026", "outletname新聞"])
    assert words == ["新聞"] and dropped == 3 and repaired == 3


def test_split_placeholder_is_rejoined():
    words, dropped, repaired = tidy_tokens(["據", "outlet", "name", "報導"])
    assert words == ["據", "報導"] and dropped == 1 and repaired == 1


def test_words_kept_and_dropped():
    words, _, _ = tidy_tokens(["好", "，", "2026", "TVBS", "Donald Trump", "AI晶片", "、", "!"])
    assert words == ["好", "tvbs", "donaldtrump", "ai晶片"]


# ------------------------------------------------------------------- rerun behaviour ----
class CountingSegmenter(Segmenter):
    def __init__(self, fail_after=None):
        super().__init__({"backend": "whitespace"})
        self.texts, self.fail_after = [], fail_after

    def __call__(self, texts):
        if self.fail_after is not None and len(self.texts) >= self.fail_after:
            raise KeyboardInterrupt("simulated interruption")
        self.texts.extend(texts)
        return super().__call__(texts)


def article(i, text):
    return {"doc_id": f"d{i}", "outlet": "cna" if i % 2 else "ltn", "month": "2026-01",
            "title": f"標題 {i}", "text": text}


@pytest.fixture
def cfg(tmp_path):
    conf = {"output_dir": str(tmp_path / "output"),
            "segmentation": {"backend": "whitespace", "chunk_size": 2, "include_title": True}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")
    c.write = lambda arts: write_jsonl_gz(c.step_dir("clean") / "articles.jsonl.gz", arts)
    return c


ARTS = [article(i, f"政府 今天 宣布 第{i}項 新 政策 。") for i in range(5)]


def test_first_run_segments_everything(cfg):
    cfg.write(ARTS)
    seg = CountingSegmenter()
    assert run_segment(cfg, seg) == {"reused": 0, "segmented": 5}
    recs = list(read_jsonl_gz(cfg.step_dir("segment") / "articles.jsonl.gz"))
    assert recs[0]["tokens"][:3] == ["標題", "政府", "今天"]      # title first
    assert (cfg.step_dir("segment") / "summary.csv").exists()


def test_rerun_reuses_everything(cfg):
    cfg.write(ARTS)
    run_segment(cfg, CountingSegmenter())
    seg = CountingSegmenter()
    assert run_segment(cfg, seg) == {"reused": 5, "segmented": 0} and seg.texts == []


def test_only_changed_and_new_articles_are_segmented(cfg):
    cfg.write(ARTS)
    run_segment(cfg, CountingSegmenter())
    changed = [dict(a) for a in ARTS] + [article(9, "新 文章 。")]
    changed[2]["text"] = "政府 今天 撤回 政策 。"                    # e.g. a cleaning rule changed it
    cfg.write(changed)
    seg = CountingSegmenter()
    assert run_segment(cfg, seg) == {"reused": 4, "segmented": 2}
    assert any("撤回" in t for t in seg.texts) and any("新 文章" in t for t in seg.texts)


def test_switching_back_costs_nothing(cfg):
    cfg.write(ARTS)
    run_segment(cfg, CountingSegmenter())
    changed = [dict(a) for a in ARTS]
    changed[0]["text"] = "完全 不同 的 內容 。"
    cfg.write(changed)
    run_segment(cfg, CountingSegmenter())
    cfg.write(ARTS)                                                  # back to the old text
    assert run_segment(cfg, CountingSegmenter())["segmented"] == 0


def test_model_change_resegments_everything(cfg):
    cfg.write(ARTS)
    run_segment(cfg, CountingSegmenter())
    cfg["segmentation"]["backend"] = "ckip"
    cfg["segmentation"]["model"] = "albert-tiny"                     # different fingerprint
    assert run_segment(cfg, CountingSegmenter())["segmented"] == 5


def test_interrupted_run_continues(cfg):
    cfg.write(ARTS)
    with pytest.raises(KeyboardInterrupt):
        run_segment(cfg, CountingSegmenter(fail_after=2))           # stops after one chunk of 2
    seg = CountingSegmenter()
    assert run_segment(cfg, seg) == {"reused": 2, "segmented": 3}
    assert not list((cfg.step_dir("segment") / "cache").glob("chunk_*"))   # merged at the end

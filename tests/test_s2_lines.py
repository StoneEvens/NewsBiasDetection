"""S2 (D-019): line-based cleaning, dup_group and the time split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steps.s2_preprocess.dedup import dup_groups  # noqa: E402
from steps.s2_preprocess.deliver import month_cuts, split_by_month  # noqa: E402
from steps.s2_preprocess.lines import clean_text, count_chars, template_lines  # noqa: E402

BODY = "台北市政府今天宣布新的交通政策，將在明年起實施，並邀請民眾提供意見。" * 3


def test_title_byline_dateline_and_editor_removed():
    text = ("台股開盤漲2點\n（中央社記者王小明台北7日電）台北股市今天開盤漲2點。（編輯：林大華）1140707\n"
            "- 2026/11/21 17:59")
    assert clean_text("cna", "台股開盤漲2點", text) == "台北股市今天開盤漲2點。"
    assert clean_text("cna", "x", "加權指數上漲。1140707") == "加權指數上漲。"
    text = f"記者李小華／台北報導\n{BODY}"
    assert clean_text("setn", "標題", text) == BODY
    assert clean_text("ltn", "t", f"〔記者李小華／台北報導〕{BODY}") == BODY


def test_captions_notices_and_embeds_removed():
    text = (f"▲民眾排隊領取物資。（圖／記者攝）\n{BODY}\n現場畫面。（記者王小明攝）\n"
            "◎拒絕暴力 請撥打110\n— Jane Doe （@janedoe） February 25, 2025")
    assert clean_text("ettoday", "標題", text) == BODY


def test_list_items_kept_and_trailer_cut():
    text = f"{BODY}\n●最佳影片：法貝爾曼\n●最佳男主角：奧斯汀巴特勒\n{BODY}\n延伸閱讀\n別的新聞標題"
    out = clean_text("cna", "標題", text)
    assert "●最佳影片：法貝爾曼" in out and "延伸閱讀" not in out and "別的新聞" not in out
    early = f"延伸閱讀\n{BODY}"                     # a marker in the first half is not a trailer
    assert clean_text("cna", "標題", early).endswith(BODY)


def test_template_lines_are_per_outlet():
    arts = [("ltn", f"第{i}篇的內文。\n點我下載APP") for i in range(10)] + [("cna", "點我下載APP")] * 9
    t = template_lines(arts, max_chars=150, min_articles=10)
    assert "點我下載APP" in t["ltn"] and "點我下載APP" not in t.get("cna", set())
    assert clean_text("ltn", "標題", f"{BODY}\n點我下載APP", t["ltn"]) == BODY


def test_count_chars_ignores_whitespace():
    assert count_chars("台 北\n市。") == 4


def test_dup_groups_need_similar_text_and_close_dates():
    other = "高雄港今天迎來今年第一艘大型郵輪，旅客將前往旗津與駁二參觀，市府派員迎接。" * 3
    arts = [{"doc_id": "a", "pub_day": "2025-01-01", "text": BODY},
            {"doc_id": "b", "pub_day": "2025-01-02", "text": BODY + "（補充）"},
            {"doc_id": "c", "pub_day": "2025-02-01", "text": BODY},          # same text, 31 days later
            {"doc_id": "d", "pub_day": "2025-01-01", "text": other},
            {"doc_id": "e", "pub_day": "2025-01-01", "text": "短文"}]
    g = dup_groups(arts)
    assert g["a"] == g["b"] == "dup_0001"
    assert g["c"] is None and g["d"] is None and g["e"] is None


def test_month_cuts_and_split():
    per_month = {f"2025-{m:02d}": 100 for m in range(1, 11)}            # 10 equal months
    cuts = month_cuts(per_month, (0.7, 0.2, 0.1))
    assert cuts == ("2025-08", "2025-10")
    assert [split_by_month(m, cuts) for m in ("2025-07", "2025-08", "2025-09", "2025-10")] == \
        ["train", "valid", "valid", "test"]


def test_segment_cached_skips_empty_text(tmp_path):
    from steps.s2_preprocess.segment import segment_cached

    calls = []

    def seg(texts):
        assert all(t.strip() for t in texts)      # an empty text never reaches the segmenter
        calls.append(len(texts))
        return [t.split() for t in texts]

    keys, cache, _, n_new = segment_cached(["", "台北 下雨"], {"backend": "whitespace"}, tmp_path, seg)
    assert cache[keys[0]] == [] and cache[keys[1]] == ["台北", "下雨"] and n_new == 1 and calls == [1]


def test_split_random_ratios_and_groups():
    from steps.s2_preprocess.deliver import split_random
    ids = [f"d{i:04d}" for i in range(1000)]
    dup = {d: None for d in ids}
    for d in ids[:30]:
        dup[d] = "g1"                               # one group of 30 stays together
    s = split_random(ids, dup, (0.7, 0.2, 0.1), seed=1)
    assert len({s[d] for d in ids[:30]}) == 1
    share = {k: sum(v == k for v in s.values()) / len(ids) for k in ("train", "valid", "test")}
    assert abs(share["train"] - 0.7) < 0.035 and abs(share["valid"] - 0.2) < 0.035
    assert s == split_random(ids, dup, (0.7, 0.2, 0.1), seed=1)


def test_config_extends(tmp_path):
    from common.config import load_config
    (tmp_path / "base.yaml").write_text("a: 1\nsec: {x: 1, y: 2}\n", encoding="utf-8")
    (tmp_path / "local.yaml").write_text("extends: base.yaml\nsec: {y: 3}\n", encoding="utf-8")
    c = load_config(tmp_path / "local.yaml")
    assert c["a"] == 1 and c["sec"] == {"x": 1, "y": 3} and "extends" not in c


def test_config_datasets_block(tmp_path, monkeypatch):   # Plan D
    from common.config import load_config
    monkeypatch.delenv("NBD_DATASET", raising=False)
    (tmp_path / "c.yaml").write_text("output_dir: out\nsec: {x: 1, y: 2}\ndatasets:\n  cook: {sec: {y: 5}}\n",
                                     encoding="utf-8")
    news, cook = load_config(tmp_path / "c.yaml"), load_config(tmp_path / "c.yaml", dataset="cook")
    assert news.dataset == "news" and news["sec"] == {"x": 1, "y": 2}
    assert cook.dataset == "cook" and cook["sec"] == {"x": 1, "y": 5}
    assert cook.output_root() == tmp_path / "out" / "cook" and news.step_dir("load") == tmp_path / "out" / "news" / "s1"
    monkeypatch.setenv("NBD_DATASET", "cook")
    assert load_config(tmp_path / "c.yaml").dataset == "cook"

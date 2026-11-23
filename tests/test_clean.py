"""S2 (clean) on made-up articles (python -m pytest tests)."""
import re
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from steps.s2_preprocess.clean import (PLACEHOLDER, clean_articles, name_regex, normalize,  # noqa: E402
                            read_patterns)

LISTS = PROJECT / "steps" / "s2_preprocess" / "resources" / "cleaning"
BYLINES = read_patterns(LISTS / "byline_patterns.tsv")
NAMES = name_regex(LISTS / "media_names.txt")
NOTICES = read_patterns(LISTS / "notice_types.tsv", flags=re.IGNORECASE)

FILLER = ["立法院今天三讀通過修正案。", "颱風明天可能登陸東部地區。", "股市今天終場上漲一百點。",
          "教育部公布新的課綱內容。", "棒球隊昨晚在主場獲勝。", "衛福部說明疫苗接種安排。",
          "交通部宣布高鐵票價調整。", "環境部發布空氣品質預報。"]
TEMPLATE = "珍惜生命請撥安心專線一九二五，自殺防治專線一九九五。"     # 27 characters
SHARED = "總統府發言人表示政府將全力協助受災民眾重建家園。"             # quoted by everyone


def art(i, outlet, extra=""):
    return {"doc_id": f"{outlet}-{i}", "outlet": outlet, "title": f"新聞{i}",
            "text": FILLER[i % len(FILLER)] + FILLER[(i + 3) % len(FILLER)] + extra}


def run(articles):
    return clean_articles(articles, BYLINES, NAMES, NOTICES, k=12, min_articles=5)


def by_id(cleaned):
    return {a["doc_id"]: a for a in cleaned}


def test_template_in_5_articles_of_one_outlet_is_removed():
    arts = [art(i, "ltn", TEMPLATE) for i in range(5)] + [art(i, "udn") for i in range(5)]
    cleaned, rep = run(arts)
    for a in cleaned[:5]:
        assert "安心專線" not in a["text"] and FILLER[0][:5] in by_id(cleaned)["ltn-0"]["text"]
    tp = rep["template_passages"]
    assert (tp["outlet"] == "ltn").any() and "suicide_prevention" in tp["notice_types"].iloc[0]
    assert rep["template_usage"].set_index("outlet").loc["ltn", "suicide_prevention"] == 5


def test_template_in_4_articles_is_kept():
    arts = [art(i, "ltn", TEMPLATE) for i in range(4)] + [art(i, "ltn") for i in range(4, 8)]
    cleaned, _ = run(arts)
    assert sum("安心專線" in a["text"] for a in cleaned) == 4


def test_passage_shared_across_outlets_is_kept():
    # 6 articles carry it, but no outlet has it in 5 of its own
    arts = ([art(i, "ltn", SHARED) for i in range(2)] + [art(i, "udn", SHARED) for i in range(2)]
            + [art(i, "cna", SHARED) for i in range(2)])
    cleaned, _ = run(arts)
    assert all(SHARED in a["text"] for a in cleaned)


@pytest.mark.parametrize("byline", [
    "（中央社記者王心妤台北14日電）",           # full-width brackets: NFKC makes them half-width
    "(中央社華盛頓30日專電)",
    "(編輯:張銘坤)1150117",
    "記者曾筠淇/綜合報導",
    "〔記者林欣穎/台北報導〕",
    "(圖/統一獅提供)",
    "(路透)",
    "圖/中央社",
    "\n本文獲「香港01」授權轉載。",
    "\n文章授權轉載自《中央社》冬季髖部骨折發生率高20%",
    "\n【原文請見女人我最大官網,未經授權,請勿轉載。】",
    "\n聽新聞\n0:00 /\n0:00",
    "(中央社華盛頓26日綜合外電報導)",
    "\n三立新聞網提醒您:",
    "\n《中天關心您|拒絕暴力行為,尊重身體自主權》",
    "\n◆保護專線:113/110",
    "\n尊重身體自主權,請撥打110、113",
])
def test_each_byline_pattern_removes_its_example(byline):
    cleaned, rep = run([art(0, "cna", byline)])
    text = cleaned[0]["text"]
    for gone in ("記者", "提供", "路透", "張銘坤", "授權", "聽新聞", "外電報導", "提醒您", "關心您", "專線", "撥打"):
        assert gone not in text
    assert rep["byline_matches"]["matches"].sum() >= 1


def test_media_names_are_replaced_but_not_inside_other_words():
    text = "據中天新聞網報導，自由時報與TVBS也報導。如日中天的球星搬進三立方公尺的房間，concepts 不變。"
    cleaned, rep = run([{"doc_id": "x", "outlet": "pts", "title": "公視獨家", "text": text}])
    out = cleaned[0]["text"]
    assert out.count(PLACEHOLDER) == 3
    assert "如日中天" in out and "三立方公尺" in out and "concepts" in out
    assert "中天新聞網" not in out and "自由時報" not in out and "TVBS" not in out
    assert cleaned[0]["title"].split()[0] == PLACEHOLDER
    assert rep["summary"]["names_replaced"].sum() == 4


def test_normalize():
    assert normalize("ＡＢＣ（測試）  看 https://example.com/x?y=1 結束") == "ABC(測試) 看 結束"
    assert normalize("第一段\n\n\n第二段  ") == "第一段\n第二段"


def test_deleted_text_leaves_a_space():
    a = {"doc_id": "y", "outlet": "cna", "title": "t", "text": "政府宣布(路透)新政策"}
    cleaned, _ = run([a])
    assert cleaned[0]["text"] == "政府宣布 新政策"


def test_summary_counts():
    arts = [art(i, "ltn", TEMPLATE) for i in range(5)]
    cleaned, rep = run(arts)
    s = rep["summary"].set_index("outlet").loc["ltn"]
    assert s["articles"] == 5 and s["articles_with_templates"] == 5
    assert 0 < s["share_templates"] < 1 and s["chars_after"] < s["chars_before"]
    assert all(a["n_chars"] == len(a["text"]) and a["n_chars_raw"] > a["n_chars"] for a in cleaned)


def test_name_gloss_repeated_in_one_outlet_is_kept():
    # repeated because the outlet covers the story often: only 6 Chinese characters
    gloss = "美國總統川普(Donald Trump)"
    cleaned, _ = run([art(i, "cna", gloss) for i in range(6)])
    assert all("美國總統川普(Donald Trump)" in a["text"] for a in cleaned)


def test_repeated_passage_counts_chinese_characters_only():
    # 21 characters, but only 9 Chinese ones: below the 12-character threshold
    short = "請上Facebook粉專2026看更多影音"
    cleaned, _ = run([art(i, "ettoday", short) for i in range(6)])
    assert all(short in a["text"] for a in cleaned)


def test_reporting_that_mentions_authorization_is_kept():
    text = "川普更授權中央情報局採取更積極的行動。\n立法院授權行政部門編列特別預算。"
    cleaned, rep = run([{"doc_id": "z", "outlet": "tvbs", "title": "t", "text": text}])
    assert cleaned[0]["text"] == text


def test_reporting_about_a_hotline_is_kept():
    text = "警方呼籲,如有疑慮可撥打165反詐騙專線查證。\n醫師提醒您多喝水。"
    cleaned, _ = run([{"doc_id": "h", "outlet": "setn", "title": "t", "text": text}])
    assert cleaned[0]["text"] == text

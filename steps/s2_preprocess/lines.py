"""S2 (clean) (python run.py clean): line-based cleaning of the article text (D-019).

Removes what comes from the outlet's page rather than its reporting: the title repeated as the
first line, bylines and wire datelines, photo captions, editor credits, hotline and warning
notices, embedded social-post signatures, and trailers (related stories, "延伸閱讀", reader
comments ...). Works line by line on the extracted text, in two layers:

1. Template lines (data-driven): a line of at most `line_max_chars` characters that appears
   verbatim in at least `line_min_articles` articles of the SAME outlet is a template line
   (hotline notices, "請繼續下滑閱讀", CNA's related-story timestamps, LTN's app ads ...).
2. Rules (this file): the patterns below, written from the 2021-01..2026-10 corpus by reading
   the most frequent first and last lines of each outlet.

Unlike the prototype (clean.py, still used by S4 for Cook's articles), media names are NOT
replaced by a placeholder and the text is not NFKC-normalised: the text stays as published.

Settings (config.yaml, section cleaning): line_max_chars (150), line_min_articles (10),
examples_per_outlet (5); section preprocess: exclude_outlets.

Output (output/<dataset>/s2/clean/):
    articles.jsonl.gz       S1 (load)'s fields with the cleaned title and text; n_chars = cleaned
                            characters excluding whitespace, n_chars_raw = before
    template_lines.json     per outlet, the template lines removed (layer 1)
    summary.csv             per outlet: articles, median characters before/after, articles left
                            with no body, articles under 150 characters
    examples.csv            a few articles per outlet, before and after
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import pandas as pd

from common.config import log, read_jsonl_gz, write_jsonl_gz

WS = re.compile(r"[ \t\u3000\u00a0\u200b]+")

# Whole-line bylines and credits (kept short: real sentences are longer).
BYLINE_LINES = [
    re.compile(r"^(?:實習|特約|駐地)?記者[\w、 ]{1,30}[／/][\w、 ]{1,15}$"),          # 記者X／台北報導, 記者X／編譯
    re.compile(r"^[\w、 ]{1,20}[／/][\w、 ]{0,10}(?:報導|編譯|整理)$"),               # 生活中心／綜合報導
    re.compile(r"^(?:圖、文|圖文|文、圖|文|圖|撰文|整理|編譯|攝影|影音|責任編輯|核稿編輯)[／/：:][^\n]{1,30}$"),
    re.compile(r"^[\w ]{1,12}[／/](?:核稿)?編輯$"),                                    # 洪詩宸/編輯, X／核稿編輯
    re.compile(r"^(?:首次上稿|更新時間|發布時間|最後更新)[：: ]?[\d:\-/ ]*$"),
    re.compile(r"^[-•] .{0,80}\d{4}/\d{2}/\d{2} \d{2}:\d{2}$"),                         # CNA related-story list
]
# Bylines / datelines at the start of the first body paragraph.
LEADING = [
    re.compile(r"^（中央社[^）]{0,50}）"),                 # （中央社記者X台北16日電）
    re.compile(r"^〔[^〕]{0,30}(?:報導|編譯|專電)〕"),       # 〔記者X／台北報導〕
    re.compile(r"^【[^】]{0,30}(?:報導|編譯)】"),
    re.compile(r"^(?:記者|文／)[\w、 ]{1,20}[／/][\w ]{1,10}報導[\s　]*"),
]
# CNA ends with （編輯：X）1140516 / （編譯：X）1150120: cut from there.
CNA_EDITOR = re.compile(r"（(?:編輯|編譯|責任編輯)：[^）]{1,20}）\s*\d{0,8}.*$")
CNA_DATECODE = re.compile(r"(?<=[。」）\d])\s*1[01]\d[01]\d[0-3]\d$")   # ROC date code, e.g. 1140707
# Photo captions: ETtoday/SETN start them with ▲, LTN and others end them with a photo credit.
CAPTION_START = re.compile(r"^[▲▼△]")
CAPTION_END = re.compile(r"[（(](?:[^（）()]{0,30}(?:攝|翻攝|圖／|圖/|圖：|擷取|取自|資料照|截圖|提供|示意圖))[^（）()]{0,20}[）)]$"
                         r"|[（(](?:路透|美聯社|法新社|歐新社|彭博|共同社|美聯|AP|AFP|Reuters|EPA|Getty Images?)[^（）()]{0,10}[）)]$")
# Trailers: everything from the marker on is navigation, related links or notices.
TRAILER = re.compile(
    r"^(?:延伸閱讀|相關新聞|更多.{0,8}報導|【(?:你可能也想看|你可能有興趣|更多新聞|延伸閱讀|更多.{0,8}報導)】|"
    r"讀者留言|發燒新聞|發燒文章|網友回應|參考資料|資料來源：?$|看更多|"
    r"[★●◆※]? ?《?(?:三立新聞網|TVBS|ETtoday新聞雲|ETtoday新聞網|中天)》?(?:新聞)?(?:提醒|關心)您)")
# Hotline / warning notices. A leading ◎ ● ※ alone is not enough: CNA uses ● for real list items.
NOTICE_LINE = re.compile(r"專線|請撥打|^[◎◆※☆★●].{0,30}(?:提醒|關心|勿|禁止|拒絕)|^https?://\S+$")
# Embedded social posts: the "— Name (@handle) February 25, 2025" signature and link lines.
EMBED_LINE = re.compile(r"^— .{0,60}[（(]@\w+[）)]|pic\.twitter\.com/|^在 Instagram 查看這則貼文$")


def norm_line(s: str) -> str:
    """Collapse spaces (incl. full-width and no-break) and strip."""
    return WS.sub(" ", s or "").strip()


def template_lines(articles, max_chars: int = 150, min_articles: int = 10) -> dict[str, set[str]]:
    """articles: iterable of (outlet, text). Per outlet, the lines of at most max_chars
    characters that appear in at least min_articles of its articles."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for outlet, text in articles:
        lines = {norm_line(x) for x in (text or "").split("\n")}
        counts[outlet].update(x for x in lines if x and len(x) <= max_chars)
    return {o: {x for x, n in c.items() if n >= min_articles} for o, c in counts.items()}


def clean_text(outlet: str, title: str | None, text: str | None, templates=frozenset()) -> str:
    """The cleaned body: paragraphs joined by a line break."""
    lines = [x for x in (norm_line(x) for x in (text or "").split("\n")) if x]
    t = norm_line(title or "")
    if lines and t and lines[0] == t:                    # body repeats the title
        lines = lines[1:]

    total, seen = sum(len(x) for x in lines) or 1, 0     # trailer: first marker in the 2nd half
    for i, x in enumerate(lines):
        if seen > total * 0.5 and TRAILER.match(x):
            lines = lines[:i]
            break
        seen += len(x)

    out = []
    for x in lines:
        if x in templates or any(p.match(x) for p in BYLINE_LINES):
            continue
        if CAPTION_START.match(x) or (len(x) <= 150 and CAPTION_END.search(x)):
            continue
        if (len(x) <= 80 and NOTICE_LINE.search(x)) or EMBED_LINE.search(x):
            continue
        x = CNA_EDITOR.sub("", x).strip()
        if outlet == "cna":
            x = CNA_DATECODE.sub("", x).strip()
        if not out:                                      # first body paragraph
            for p in LEADING:
                x = p.sub("", x).strip()
        if x:
            out.append(x)
    return "\n".join(out)


def count_chars(text: str) -> int:
    """Characters excluding whitespace (punctuation counts). This is s2_articles' n_chars."""
    return len(re.sub(r"\s", "", text or ""))


def run_clean(cfg):
    if cfg.dataset == "cook":                     # the prototype's cleaning, Cook's lists (Plan D)
        from steps.s2_preprocess.cook_clean import run_clean_cook
        return run_clean_cook(cfg)
    src = cfg.step_dir("load") / "articles.jsonl.gz"
    if not src.exists():
        raise RuntimeError("No articles yet. Run 'python run.py load' first.")
    c = cfg.get("cleaning") or {}
    exclude = set((cfg.get("preprocess") or {}).get("exclude_outlets") or [])
    articles = [a for a in read_jsonl_gz(src) if a["outlet"] not in exclude]
    templates = template_lines(((a["outlet"], a["text"]) for a in articles),
                               int(c.get("line_max_chars", 150)), int(c.get("line_min_articles", 10)))
    cleaned = []
    for a in articles:
        text = clean_text(a["outlet"], a.get("title"), a.get("text"), templates.get(a["outlet"], set()))
        cleaned.append({**a, "title": norm_line(a.get("title")), "text": text,
                        "n_chars": count_chars(text), "n_chars_raw": count_chars(a.get("text"))})

    out = cfg.step_dir("clean")
    write_jsonl_gz(out / "articles.jsonl.gz", cleaned)
    (out / "template_lines.json").write_text(
        json.dumps({o: sorted(s) for o, s in sorted(templates.items())}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    df = pd.DataFrame(cleaned)
    summary = df.groupby("outlet").agg(
        articles=("doc_id", "size"), median_chars_raw=("n_chars_raw", "median"),
        median_chars=("n_chars", "median"), no_body=("n_chars", lambda s: int((s == 0).sum())),
        under_150=("n_chars", lambda s: int(((s > 0) & (s < 150)).sum()))).reset_index()
    summary["template_lines"] = summary["outlet"].map(lambda o: len(templates.get(o, ())))
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    n_ex = int(c.get("examples_per_outlet", 5))
    raw = {a["doc_id"]: a.get("text") or "" for a in articles}
    ex = df[["doc_id", "outlet", "title", "text"]].assign(text_before=df["doc_id"].map(raw))
    ex = ex.sample(frac=1, random_state=42).groupby("outlet").head(n_ex).sort_values("outlet")
    ex.to_csv(out / "examples.csv", index=False, encoding="utf-8-sig")
    for r in summary.itertuples():
        log.info("%-8s %6d articles, median %4d -> %4d characters, %d with no body", r.outlet,
                 r.articles, r.median_chars_raw, r.median_chars, r.no_body)
    log.info("Saved %d cleaned articles to %s (excluded outlets: %s)", len(cleaned), out,
             ", ".join(sorted(exclude)) or "none")
    return cleaned

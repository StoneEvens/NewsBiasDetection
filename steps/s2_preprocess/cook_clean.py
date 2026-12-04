"""S2 (clean) for the cook dataset (Plan D): the prototype's cleaning (clean.py) with the Cook
outlets' extra lists, as S4 (cook) did before. The line-based cleaning of D-019 is for our
outlets: it needs a line repeated in at least line_min_articles articles of one outlet, and the
Cook outlets have a few dozen articles each.

    1. the site name is removed from titles ("-新華網", "_澎湃新聞-The Paper"), and a first text line
       repeating the title is dropped (some pages print the title twice)
    2. clean.py's bylines, repeated templates and media names, with the cleaning section's lists
       plus cook.media_names_file and cook.byline_patterns_file

Output (output/cook/s2/clean/): articles.jsonl.gz (S1's fields, title and text cleaned, n_chars
without whitespace), cleaning_report.csv, byline_matches.csv, template_passages.csv, examples.csv.
"""
from __future__ import annotations

import re

import pandas as pd

from common.config import log, read_jsonl_gz, write_jsonl_gz
from steps.s2_preprocess.clean import clean_articles, name_regex, normalize, read_patterns

# Site names at the end of titles: "-新華網", "_輿論場_澎湃新聞-The Paper"
_TITLE_SUFFIX = re.compile(r"(?:(?:_[^_\n]{1,12})*_澎湃新聞-The Paper|-新華網)\s*$")
_HEADLINE_PREFIX = re.compile(r"^(?:原標題|題)\s*:\s*")


def tidy_title_and_lead(a):
    """Remove the site name from the title, and a first text line that repeats the title."""
    title = _TITLE_SUFFIX.sub("", normalize(a["title"])).strip()
    lines = normalize(a["text"]).split("\n")
    if lines:
        first = _HEADLINE_PREFIX.sub("", lines[0]).strip()
        if first and (first == title or (len(first) >= 10 and title.startswith(first))):
            lines = lines[1:]
    b = dict(a)
    b.update(title=title, text="\n".join(lines))
    return b


def run_clean_cook(cfg):
    from steps.s2_preprocess.lines import count_chars
    src = cfg.step_dir("load") / "articles.jsonl.gz"
    if not src.exists():
        raise RuntimeError("No Cook articles yet. Run 'python run.py load --dataset cook' first.")
    c, cl = cfg.get("cook") or {}, cfg.get("cleaning") or {}
    articles = list(read_jsonl_gz(src))
    raw = [tidy_title_and_lead(a) for a in articles]
    patterns = read_patterns(cfg.path(cl.get("byline_patterns_file", "steps/s2_preprocess/resources/cleaning/byline_patterns.tsv")))
    patterns += read_patterns(cfg.path(c.get("byline_patterns_file", "steps/s4_frames/resources/cleaning/byline_patterns_cook.tsv")))
    names = name_regex(cfg.path(cl.get("media_names_file", "steps/s2_preprocess/resources/cleaning/media_names.txt")),
                       cfg.path(c.get("media_names_file", "steps/s4_frames/resources/cleaning/media_names_cook.txt")))
    cleaned, rep = clean_articles(
        raw, patterns, names,
        read_patterns(cfg.path(cl.get("notice_types_file", "steps/s2_preprocess/resources/cleaning/notice_types.tsv")),
                      flags=re.IGNORECASE),
        k=int(cl.get("template_min_chinese_chars", 12)), min_articles=int(cl.get("template_min_articles", 5)))
    for a in cleaned:
        a["n_chars"] = count_chars(a["text"])          # s2_articles: characters without whitespace
    out = cfg.step_dir("clean")
    write_jsonl_gz(out / "articles.jsonl.gz", cleaned)
    rep["summary"].to_csv(out / "cleaning_report.csv", index=False, encoding="utf-8-sig")
    for name in ("byline_matches", "template_passages"):
        rep[name].to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    n_ex = int(c.get("examples_per_outlet", 3))
    pd.DataFrame([{"doc_id": a["doc_id"], "outlet": a["outlet"], "title_before": a["title"], "text_before": a["text"],
                   "title_after": b["title"], "text_after": b["text"]} for a, b in zip(articles, cleaned)]) \
        .sample(frac=1, random_state=42).groupby("outlet").head(n_ex).sort_values("outlet") \
        .to_csv(out / "examples.csv", index=False, encoding="utf-8-sig")
    log.info("Saved %d cleaned Cook articles to %s", len(cleaned), out)
    return cleaned

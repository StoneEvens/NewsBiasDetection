"""S2 原型清理（棨翔）。S2 的交付已改用 lines.py（D-019）；這裡的 clean_articles 等函式仍是
公開介面，S4 用它處理 Cook 的文章。以下為原型說明。

S2 (clean): remove text that comes from the outlet's page, not its reporting.

Outlets attach standard text to many articles (crisis-hotline and anti-violence notices,
investment-risk disclaimers, app promotions, donation appeals) and name themselves. These
contain exactly the words the axes measure (暴力, 風險, 傷害, 自由 ...), so left in they would
make an outlet look "framed" by its own page template. Everything here works on the plain text,
before word segmentation (S2 (segment)).

For every article, in this order:
  1. normalize   Unicode NFKC (full-width letters and brackets become half-width), URLs
                 removed, spaces collapsed (line breaks kept)
  2. bylines     every match of a pattern in byline_patterns.tsv is deleted (reporter lines,
                 datelines, photo credits, reprint notices, outlet reminders, hotline lines,
                 audio-player labels: text that
                 differs in every article, so the template rule can't catch it)
  3. templates   any passage with at least template_min_chinese_chars Chinese characters
                 (Latin letters, digits and punctuation don't count) that appears in at least
                 template_min_articles articles of the SAME outlet is deleted; passages shared
                 across different outlets (quotes, official statements) are kept
  4. names       media names in media_names.txt become the placeholder word "outletname",
                 which S2 (segment) drops after segmentation
Titles get steps 1 and 4 only. Deleted text is replaced by a space, so the characters on
either side can't fuse into a false word.

Settings (config.yaml, section cleaning): media_names_file, byline_patterns_file,
notice_types_file, template_min_chinese_chars (12), template_min_articles (5),
examples_per_outlet (5).

Output (output/<dataset>/s2/clean/):
    articles.jsonl.gz      S1 (load)'s fields with the cleaned title and text (n_chars = cleaned
                           length, n_chars_raw = before). The input for S2 (segment)
    summary.csv            per outlet: characters before/after (placeholders not counted),
                           share removed as bylines and as templates, names replaced
    byline_matches.csv     per pattern and outlet: matches and examples
    template_passages.csv  per outlet: each removed passage, in how many articles, notice types
    template_usage.csv     per outlet: articles carrying each notice type
    examples.csv           a few articles per outlet, before and after
"""
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from common.config import log, read_jsonl_gz, write_jsonl_gz

from common.text import PLACEHOLDER  # noqa: E402  (shared with S3, S4)

_URL = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_SPACES = re.compile(r"[ \t　\xa0]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


# ------------------------------------------------------------------------------ lists ----
def _lines(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            yield line


def read_patterns(path, flags=0):
    """name <TAB> regex lines -> [(name, compiled regex)]."""
    out = []
    for line in _lines(path):
        if "\t" not in line:
            raise ValueError(f"{path}: expected 'name<TAB>regex', got {line!r}")
        name, rx = line.split("\t", 1)
        out.append((name.strip(), re.compile(rx.strip(), flags=flags)))
    return out


def name_regex(*paths):
    """One regex for every media name in the given files; "re:" lines are regular expressions."""
    parts = []
    for e in (line.strip() for path in paths for line in _lines(path)):
        if e.startswith("re:"):
            parts.append(e[3:])
        elif e.isascii():   # Latin names must not match inside Latin words ("pts" in "concepts")
            parts.append(rf"(?<![A-Za-z]){re.escape(e)}(?![A-Za-z])")
        else:
            parts.append(re.escape(e))
    if not parts:
        return None
    # longest first, so 中天新聞網 wins over 中天 (lookarounds don't count toward the length)
    parts.sort(key=lambda p: len(re.sub(r"\(\?<?[!=][^)]*\)", "", p).replace("\\", "")),
               reverse=True)
    return re.compile("|".join(f"(?:{p})" for p in parts), flags=re.IGNORECASE)


# ---------------------------------------------------------------------- text helpers ----
def normalize(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = _URL.sub(" ", s)
    s = _SPACES.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    return _BLANK_LINES.sub("\n", s).strip()


def tidy(s):
    """Collapse the spaces left where text was deleted."""
    return normalize(s)


class Bylines:
    """Deletes byline matches and remembers counts and examples per pattern and outlet."""

    def __init__(self, patterns):
        self.patterns = patterns
        self.rx = (re.compile("|".join(f"(?P<p{i}>{rx.pattern})" for i, (_, rx) in enumerate(patterns)))
                   if patterns else None)    # case-sensitive, as written in the file
        self.counts = defaultdict(Counter)
        self.examples = defaultdict(list)

    def __call__(self, text, outlet):
        """Return (text without bylines, number of characters removed)."""
        if self.rx is None:
            return text, 0
        removed = 0

        def drop(m):
            nonlocal removed
            name = self.patterns[int(m.lastgroup[1:])][0]
            self.counts[name][outlet] += 1
            if len(self.examples[(name, outlet)]) < 5:
                self.examples[(name, outlet)].append(m.group())
            removed += len(m.group())
            return " "
        return self.rx.sub(drop, text), removed

    def report(self):
        rows = [{"pattern": n, "outlet": o, "matches": c,
                 "examples": " | ".join(self.examples[(n, o)])}
                for n, _ in self.patterns for o, c in sorted(self.counts[n].items())]
        return pd.DataFrame(rows, columns=["pattern", "outlet", "matches", "examples"])


# ------------------------------------------------------------------------- templates ----
# Only Chinese characters count toward a passage's length: a name gloss such as
# 美國總統川普(Donald Trump) repeats because an outlet covers a story often, and its Latin
# letters must not push it over the threshold. Latin letters, digits and punctuation inside a
# repeated passage are removed with it.
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def chinese_positions(text):
    """Positions of the Chinese characters in a text, and those characters as one string."""
    pos = [i for i, ch in enumerate(text) if _CJK.match(ch)]
    return pos, "".join(text[i] for i in pos)


def find_templates(texts_by_outlet, k, min_articles):
    """{outlet: [text, ...]} -> {outlet: set of k-Chinese-character sequences found in at least
    min_articles of that outlet's articles}."""
    bad = {}
    for outlet, texts in texts_by_outlet.items():
        counts = Counter()
        for t in texts:
            c = chinese_positions(t)[1]
            counts.update({c[i:i + k] for i in range(len(c) - k + 1)})
        bad[outlet] = {s for s, n in counts.items() if n >= min_articles}
    return bad


def template_spans(text, bad, k):
    """Character spans [(start, end)] of the text covered by repeated sequences, merged. A span
    runs from the first to the last Chinese character of the sequence."""
    if not bad:
        return []
    pos, c = chinese_positions(text)
    spans = []
    for i in range(len(c) - k + 1):
        if c[i:i + k] in bad:
            a, b = pos[i], pos[i + k - 1] + 1
            if spans and a <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
    return [tuple(x) for x in spans]


def cut(text, spans):
    out, last = [], 0
    for a, b in spans:
        out.append(text[last:a])
        out.append(" ")
        last = b
    out.append(text[last:])
    return "".join(out)


def notice_types(passage, rules):
    s = re.sub(r"\s+", "", passage)
    hits = [name for name, rx in rules if rx.search(s)]
    return hits or ["other_template"]


# ------------------------------------------------------------------------------ step ----
def clean_articles(articles, byline_patterns, names_rx, notice_rules, k=12, min_articles=5):
    """Clean a list of article dicts (doc_id, outlet, title, text, ...).
    Returns (cleaned articles, reports dict of DataFrames)."""
    bylines = Bylines(byline_patterns)
    stage = []                                   # per article: text after bylines
    for a in articles:
        raw = normalize(a.get("text"))
        text, by_chars = bylines(raw, a["outlet"])
        stage.append((raw, text, by_chars))

    by_outlet = defaultdict(list)
    for a, (_, text, _) in zip(articles, stage):
        by_outlet[a["outlet"]].append(text)
    bad = find_templates(by_outlet, k, min_articles)
    log.info("Repeated passages (%d+ Chinese characters in %d+ articles) per outlet: %s", k, min_articles,
             ", ".join(f"{o} {len(s)}" for o, s in sorted(bad.items())))

    passages = defaultdict(Counter)              # (outlet, passage) -> articles
    usage = defaultdict(Counter)                 # outlet -> notice type -> articles
    stats = defaultdict(Counter)
    out = []
    for a, (raw, text, by_chars) in zip(articles, stage):
        o = a["outlet"]
        spans = template_spans(text, bad.get(o), k)
        types = set()
        for s, e in spans:
            p = text[s:e].strip()
            passages[o][p] += 1
            types.update(notice_types(p, notice_rules))
        for t in types:
            usage[o][t] += 1
        tmpl_chars = sum(e - s for s, e in spans)
        body = tidy(cut(text, spans))
        title = normalize(a.get("title"))
        n_names = 0
        if names_rx is not None:
            body, n1 = names_rx.subn(f" {PLACEHOLDER} ", body)
            title, n2 = names_rx.subn(f" {PLACEHOLDER} ", title)
            body, title, n_names = tidy(body), tidy(title), n1 + n2
        st = stats[o]
        st["articles"] += 1
        st["chars_before"] += len(raw)
        st["byline_chars"] += by_chars
        st["template_chars"] += tmpl_chars
        st["articles_with_templates"] += bool(spans)
        st["names_replaced"] += n_names
        st["chars_after"] += len(body.replace(PLACEHOLDER, ""))   # placeholders not counted
        rec = dict(a)
        rec.update(title=title, text=body, n_chars=len(body), n_chars_raw=len(a.get("text") or ""))
        out.append(rec)

    summary = pd.DataFrame([
        {"outlet": o, "articles": s["articles"], "chars_before": s["chars_before"],
         "chars_after": s["chars_after"],
         "share_bylines": round(s["byline_chars"] / max(s["chars_before"], 1), 4),
         "share_templates": round(s["template_chars"] / max(s["chars_before"], 1), 4),
         "articles_with_templates": s["articles_with_templates"],
         "names_replaced": s["names_replaced"]}
        for o, s in sorted(stats.items())])
    tp = pd.DataFrame([
        {"outlet": o, "articles": n, "chars": len(p),
         "notice_types": ";".join(notice_types(p, notice_rules)), "passage": p}
        for o, c in sorted(passages.items()) for p, n in c.most_common()],
        columns=["outlet", "articles", "chars", "notice_types", "passage"])
    type_names = [n for n, _ in notice_rules] + ["other_template"]
    tu = pd.DataFrame({o: {t: usage[o].get(t, 0) for t in type_names} for o in sorted(stats)}).T
    tu.insert(0, "articles", [stats[o]["articles"] for o in tu.index])
    tu.index.name = "outlet"
    tu = tu.loc[:, (tu != 0).any(axis=0) | (tu.columns == "articles")].reset_index()
    return out, {"summary": summary, "byline_matches": bylines.report(),
                 "template_passages": tp, "template_usage": tu}


def run_clean(cfg):
    src = cfg.step_dir("load") / "articles.jsonl.gz"
    if not src.exists():
        raise RuntimeError("No articles yet. Run 'python run.py load' first.")
    c = cfg.get("cleaning") or {}
    articles = list(read_jsonl_gz(src))
    cleaned, rep = clean_articles(
        articles,
        read_patterns(cfg.path(c.get("byline_patterns_file", "steps/s2_preprocess/resources/cleaning/byline_patterns.tsv"))),
        name_regex(cfg.path(c.get("media_names_file", "steps/s2_preprocess/resources/cleaning/media_names.txt"))),
        read_patterns(cfg.path(c.get("notice_types_file", "steps/s2_preprocess/resources/cleaning/notice_types.tsv")),
                      flags=re.IGNORECASE),
        k=int(c.get("template_min_chinese_chars", 12)), min_articles=int(c.get("template_min_articles", 5)))

    out = cfg.step_dir("clean")
    write_jsonl_gz(out / "articles.jsonl.gz", cleaned)
    for name, df in rep.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")

    n_ex = int(c.get("examples_per_outlet", 5))
    before = pd.DataFrame(articles)[["doc_id", "outlet", "title", "text"]]
    after = pd.DataFrame(cleaned)[["doc_id", "title", "text"]]
    ex = before.merge(after, on="doc_id", suffixes=("_before", "_after"))
    ex = ex.sample(frac=1, random_state=42).groupby("outlet").head(n_ex).sort_values("outlet")
    ex.to_csv(out / "examples.csv", index=False, encoding="utf-8-sig")

    s = rep["summary"]
    for r in s.itertuples():
        log.info("%-8s removed: bylines %.1f%%, templates %.1f%% of characters; %d names replaced",
                 r.outlet, 100 * r.share_bylines, 100 * r.share_templates, r.names_replaced)
    log.info("Saved %d cleaned articles to %s", len(cleaned), out)
    return cleaned, rep

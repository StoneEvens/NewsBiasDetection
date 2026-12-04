"""S4 (llm_labels) (python run.py llm_labels): frame labels from language models (docs: roadmap Plan 8).

Language models served by LM Studio read Cook et al.'s 14 frame definitions (Table 1 word for
word, with a Chinese translation: steps/s4_frames/resources/frames/frame_definitions.tsv; no other instructions,
as the human coders saw them) and an article (title and the first `chars` characters of the
cleaned text), and give every frame a strength: 0 absent, 1 mentioned, 2 clearly used, 3 central.
Strength >= `present_at` (2) counts as present.

Each run labels its own dataset (Plan D): news (ours; a sample, or every article with per_month:
all) or cook (Cook et al.'s coded articles, to check the models against the human coders and to
fit the cut-offs). The two voting models are S3's (cap.models, D-021, D-024); extra_models are
asked too, outside the vote unless vote: true. The models are combined by `vote`:
    mean      (default) the models' strengths are added (0 to 3 x models); a frame is present when
              the total reaches the frame's cut-off. cutoff: share or f1 reads the cut-offs from the
              file tools/cutoffs/fit_cutoffs.py writes (steps/s4_frames/resources/cutoffs/, fitted on
              Cook's train + dev articles; Plan D). cutoff: fixed uses mean strength >= `mean_at`
              for every frame.
    majority  present when more than half of the models give strength >= `present_at`.
The average strength is kept too, as a graded score.

Benchmark (cook): per source (each model, the vote) and frame, AUC against Cook's final labels,
precision, recall, F1, and F1 against each of the two coders; the human bar is coder 1 against
coder 2. error_overlap.csv shows how often two models make the same mistake.

Output (output/<dataset>/s4/llm_labels/):
    labels.csv          per article, model, thinking setting and note: strength per frame
    vote.csv            per article: present by the vote (0/1) and mean strength
    benchmark.csv       cook: per split (all, train_dev, test), source and frame, plus ALL rows
    error_overlap.csv   cook: per pair of models, share of mistakes in common
    check_sample.csv    news: our articles to hand check (vote labels; kept once marked)
    failures.csv, cache/, info.json
Answers are cached per model, thinking setting and prompt, so rerunning or adding a model only
asks for what is missing.
"""
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd

from common.text import PLACEHOLDER
from common.config import log
import steps.s3_topics as T

SYSTEM = ("你是新聞框架（news frame）分析助理。依照給定的框架定義，判斷新聞文章使用了哪些框架。"
          "不要評論文章立場，也不要判斷真假。只輸出 JSON。")
SCALE = "0 = 沒有使用；1 = 只是順帶提及；2 = 明確使用；3 = 文章的核心框架"


# ------------------------------------------------------------------------- definitions ----
def load_definitions(path):
    df = pd.read_csv(path, sep="\t", comment="#", dtype=str, encoding="utf-8").fillna("")
    need = ["frame", "name_en", "definition_en", "name_zh", "definition_zh"]
    if list(df.columns[:5]) != need:
        raise ValueError(f"{path}: expected the columns {', '.join(need)}")
    if df["frame"].duplicated().any() or df.empty:
        raise ValueError(f"{path}: no frames, or a frame appears twice")
    return df


def prompt(defs, title, text, chars, note=""):
    lines = "\n".join(f"- {r.frame}（{r.name_en}／{r.name_zh}）\n  {r.definition_en}\n  {r.definition_zh}"
                      for r in defs.itertuples())
    body = re.sub(r"\s+", " ", (text or "").replace(PLACEHOLDER, "")).strip()[:chars]
    title = re.sub(r"\s+", " ", (title or "").replace(PLACEHOLDER, "")).strip()
    note = f"{note.strip()}\n\n" if note and note.strip() else ""
    return (f"{note}以下是 {len(defs)} 種新聞框架的定義（英文原文與中文翻譯）。一篇文章可以同時使用多種框架。"
            f"請為每一種框架打一個強度分數：{SCALE}。\n\n框架：\n{lines}\n\n標題：{title}\n內文開頭：{body}")


def answer_format(codes):
    example = ", ".join(f'"{c}": 0' for c in codes)
    return f"\n\n只輸出一個 JSON 物件，不要其他文字；每個框架代碼都要有，值為 0 到 3 的整數，格式：{{{example}}}"


def parse(content, codes):
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", content, flags=re.S)
    if not m:
        raise ValueError(f"no JSON in answer: {content[:120]!r}")
    d = json.loads(m.group(0))
    norm = {re.sub(r"[^a-z]", "", str(k).lower()): v for k, v in d.items()}
    want = {c: re.sub(r"[^a-z]", "", c.lower()) for c in codes}
    # a frame name the model misspelled (e.g. "Eeconomic") is matched to the closest unused name
    # in the answer, if they are nearly the same (similarity 0.9 or more); never two frames to one name
    import difflib
    spare = [k for k in norm if k not in want.values()]
    for c, w in want.items():
        if w not in norm and spare:
            best = max(spare, key=lambda k: difflib.SequenceMatcher(None, w, k).ratio())
            if difflib.SequenceMatcher(None, w, best).ratio() >= 0.9:
                norm[w] = norm[best]
                spare.remove(best)
    out = {}
    for c in codes:
        v = norm.get(want[c])
        if v is None:
            raise ValueError(f"no strength for {c}")
        try:
            v = int(round(float(v)))
        except (TypeError, ValueError):
            raise ValueError(f"strength for {c} is not a number: {v!r}") from None
        out[c] = min(3, max(0, v))
    return out


class FakeModel:
    """For the tests: strength 3 for every frame code found in the title line, 0 otherwise; a
    model whose name contains "shy" gives 1 instead of 3 to every third frame."""

    def __init__(self, model="fake"):
        self.model, self.calls = model, 0

    def __call__(self, user, codes):
        self.calls += 1
        title = user.split("標題：", 1)[1].split("\n", 1)[0]
        if "FAIL" in title:
            return "not json"
        shy = "shy" in self.model
        return json.dumps({c: (1 if shy and k % 3 == 0 else 3) if c in title else 0 for k, c in enumerate(codes)})


# ------------------------------------------------------------------------------- data ----
def _draw(docs, n, seed):
    """n articles, the same number per outlet (the remainder to randomly chosen outlets)."""
    rng = np.random.default_rng(seed)
    outlets = sorted(docs["outlet"].unique())
    if n >= len(docs):
        return docs.copy()
    per = {o: n // len(outlets) for o in outlets}
    for o in rng.choice(outlets, n % len(outlets), replace=False):
        per[o] += 1
    parts = [g.sample(min(per[o], len(g)), random_state=int(rng.integers(1 << 30))) for o, g in docs.groupby("outlet")]
    return pd.concat(parts).sort_index()


def sample_ours(docs, n, seed, base=274):
    """n articles, the same number per outlet. Nested: a sample larger than `base` always contains
    the `base`-article sample (the articles labelled first), so growing the sample only labels the
    new articles; each outlet's further articles follow in a fixed random order."""
    if n >= len(docs):
        return docs.copy()
    if n <= base:
        return _draw(docs, n, seed)
    first = set(_draw(docs, base, seed)["doc_id"])
    rng = np.random.default_rng(seed + 1)
    outlets = sorted(docs["outlet"].unique())
    per = {o: n // len(outlets) for o in outlets}
    for o in rng.choice(outlets, n % len(outlets), replace=False):
        per[o] += 1
    parts = []
    for o, g in docs.groupby("outlet"):
        keep = g[g["doc_id"].isin(first)]
        rest = g[~g["doc_id"].isin(first)].sample(frac=1, random_state=int(rng.integers(1 << 30)))
        parts.append(pd.concat([keep, rest]).head(max(per[o], len(keep))))
    return pd.concat(parts).sort_index()


def sample_by_month(docs, per_month, seed, prefer=()):
    """Plan 1b: per_month articles in every month, the same number per outlet (the remainder to
    the first outlets in alphabetical order). Articles already labelled (`prefer`) come first, then
    a random order fixed per month and outlet, so the sample only grows: a larger per_month, or a
    rerun after more months are added, keeps every article labelled so far."""
    prefer = set(prefer)
    parts = []
    for month, g in docs.groupby("month", sort=True):
        n = min(per_month, len(g))
        outlets = sorted(g["outlet"].unique())
        quota = {o: n // len(outlets) + (i < n % len(outlets)) for i, o in enumerate(outlets)}
        for o, go in g.groupby("outlet", sort=True):
            key = sum(ord(c) for c in f"{month}|{o}")
            old = go[go["doc_id"].isin(prefer)]
            new = go[~go["doc_id"].isin(prefer)].sample(frac=1, random_state=(seed * 100003 + key) % (1 << 31))
            parts.append(pd.concat([old, new]).head(max(quota[o], 0)))
    return pd.concat(parts).sort_index()


def voting_models(cap: dict, options: dict) -> list[dict]:
    """S4's two voting models are S3's (cap.models, D-021): one list in the config, so the keys in
    s3_topics and s4_frames_llm are the same (D-024). From each cap entry: key, model, base_url,
    concurrency, offline; vLLM (the default backend) is asked through the OpenAI API with the entry's
    reasoning effort (none = thinking off), LM Studio (backend: lmstudio) through its native API with
    thinking off. llm_labels.model_options.<key> adds or overrides S4-only settings (think,
    send_reasoning, note, reasoning_effort, api, ...)."""
    from common.models import config_keys
    config_keys(cap, "cap")
    out = []
    for c in cap.get("models") or []:
        m = {k: c[k] for k in ("key", "model", "base_url", "concurrency", "offline") if c.get(k) is not None}
        if c.get("backend") == "lmstudio":
            m["api"] = "native"
        else:
            m["api"] = "openai"
            if str(c.get("reasoning", "low")) != "none":
                m["reasoning_effort"] = str(c.get("reasoning", "low"))
        m["think"] = False
        m.update(options.get(c["key"]) or {})
        m["vote"] = True
        out.append(m)
    return out


def settings(cfg):
    """llm_labels section; settings it leaves out come from the topics section."""
    f = cfg.get("llm_labels") or {}
    old = {}
    t = cfg.get("topics") or {}

    def get(k, default):
        return f.get(k, old.get(k, default))

    s = {
        "definitions_file": get("definitions_file", "steps/s4_frames/resources/frames/frame_definitions.tsv"),
        "dataset_file": get("dataset_file", "steps/s4_frames/resources/framing/chinese_news_framing_dataset.csv"),
        "backend": get("backend", "lmstudio"),
        "cutoffs_file": f.get("cutoffs_file") or "",
        "chars": int(get("chars", 1500)),
        "max_tokens": int(get("max_tokens", 400)),
        "think_max_tokens": int(get("think_max_tokens", 8000)),
        "timeout": float(get("timeout", 300)),
        "think_timeout": float(get("think_timeout", 1200)),
        "concurrency": int(get("concurrency", t.get("concurrency", 3))),
        "sample_size": int(get("sample_size", 274)),
        "sample_seed": int(get("sample_seed", 42)),
        "sample_base": int(get("sample_base", 274)),
        # "all" = every article S5 scored, no sampling (D-021); a number = Plan 1b's monthly sample
        "per_month": "all" if str(f.get("per_month")).lower() == "all" else
                     (int(f["per_month"]) if f.get("per_month") else None),
        "present_at": int(get("present_at", 2)),
        "vote": str(f.get("vote", "mean")),
        "cutoff": str(f.get("cutoff", "share")),
        "mean_at": float(f.get("mean_at", 1.5)),
        "check_per_frame": int(get("check_per_frame", 10)),
        "notes": dict(f.get("notes") or {}),
        "seed": int(get("seed", 42)),
    }
    for k in ("base_url", "api", "context_length"):
        s[k] = get(k, None) if get(k, None) not in (None, "") else t.get(k)
    if f.get("models"):
        raise ValueError("llm_labels.models is no longer used: S4 votes with S3's two models, cap.models "
                         "(D-021, D-024); S4-only settings go in llm_labels.model_options.<key>, other "
                         "models in llm_labels.extra_models")
    s["models"] = []
    for m in voting_models(cfg.get("cap") or {}, f.get("model_options") or {}) + \
            [dict(x, vote=bool(x.get("vote", False))) for x in f.get("extra_models") or []]:
        m = {"model": m} if isinstance(m, str) else dict(m)
        if not m.get("model"):
            raise ValueError("llm_labels: every model needs a model name as LM Studio lists it")
        m["think"] = bool(m.get("think", False))
        m["note"] = str(m.get("note") or "")
        if m["note"] and m["note"] not in s["notes"]:
            raise ValueError(f"llm_labels: note {m['note']!r} is not in llm_labels.notes")
        m["vote"] = bool(m.get("vote", True))
        m["send_reasoning"] = bool(m.get("send_reasoning", True))   # false: never send the thinking setting
        m.setdefault("concurrency", s["concurrency"])
        m["source"] = source_name(m["model"], m["think"], m["note"])
        s["models"].append(m)
    if len({m["source"] for m in s["models"]}) < len(s["models"]):
        raise ValueError("llm_labels: a model appears twice (cap.models and extra_models) with the same thinking setting and note")
    if s["vote"] not in ("majority", "mean"):
        raise ValueError("llm_labels.vote: majority or mean")
    if s["cutoff"] not in ("share", "fixed", "f1"):
        raise ValueError("llm_labels.cutoff: share, fixed or f1")
    if f.get("sets"):
        raise ValueError("llm_labels.sets is no longer used: each run labels its own dataset (--dataset news | "
                         "cook, Plan D)")
    return s


def source_name(model, think, note=""):
    """Also the cache key prefix (without a note the same as the old step 8b's, so its answers are reused)."""
    return f"{model}|{'think_on' if think else 'think_off'}" + (f"|{note}" if note else "")


def gather(cfg, s):
    """The run's dataset's articles from its S2 deliverable (s2_articles, through load_articles;
    Plans C and D): DataFrame(doc_id, outlet, title, text, group, split). doc_id is the article's
    URL, as in the cache and labels.csv. news: per_month or sample_size picks a sample (all when
    per_month is all); cook: every article. group (only shown in check_sample.csv): the agreed CAP
    label of s3_topics when there is one, else "other"."""
    from steps.s2_preprocess import load_articles
    arts = load_articles()
    df = pd.DataFrame({"doc_id": [a["url"] for a in arts], "outlet": [a["outlet"] for a in arts],
                       "month": [a.get("month") for a in arts], "split": [a["split"] for a in arts],
                       "title": [a.get("title") or "" for a in arts], "text": [a.get("text") or "" for a in arts]})
    group = {}
    try:
        from steps.s3_topics import load_topics
        url = {a["article_id"]: a["url"] for a in arts}
        group = {url[r["article_id"]]: r["cap_label"] for r in load_topics()
                 if r["cap_label"] and r["article_id"] in url}
    except FileNotFoundError:
        log.info("No s3_topics yet: check_sample.csv shows every group as other")
    if cfg.dataset == "news":
        if s["per_month"] == "all":
            log.info("Our articles: all %d of s2_articles (per_month: all)", len(df))
        else:
            lab = cfg.step_dir("llm_labels") / "labels.csv"
            prefer = pd.read_csv(lab, encoding="utf-8-sig", usecols=["doc_id"])["doc_id"] if lab.exists() else []
            keep = (sample_by_month(df, s["per_month"], s["sample_seed"], prefer) if s["per_month"]
                    else sample_ours(df, s["sample_size"], s["sample_seed"], s["sample_base"]))
            df = df[df["doc_id"].isin(set(keep["doc_id"]))]
            log.info("Our sample: %d articles", len(df))
    else:
        log.info("%s: all %d articles of s2_articles", cfg.dataset, len(df))
    df = df.reset_index(drop=True)
    df["group"] = [group.get(d) or "other" for d in df["doc_id"]]
    return df


def cutoffs_file(cfg, s):
    """The cut-off file S4 reads (llm_labels.cutoffs_file, else the tool's default for the two
    voting models: steps/s4_frames/resources/cutoffs/cutoffs_<key1>_<key2>.csv; Plan D)."""
    if s.get("cutoffs_file"):
        return cfg.path(s["cutoffs_file"])
    keys = [m["key"] for m in s["models"] if m["vote"]]
    return cfg.path(f"steps/s4_frames/resources/cutoffs/cutoffs_{'_'.join(keys)}.csv")


# --------------------------------------------------------------------------- labelling ----
class CacheOnly:
    """offline: true (D-021): the model's answers must all come from the cache, so its server
    need not run (e.g. another model has the GPUs). Asking it anything is an error."""

    def __init__(self, model):
        self.model, self.fmt, self.stats = model, "", []

    def __call__(self, user, ids):
        raise RuntimeError(f"{self.model} is offline (offline: true) but an answer "
                           "is missing from the cache; start its server and remove offline")


def make_client(s, m):
    if s["backend"] == "fake":
        return FakeModel(m["model"])
    if m.get("offline"):
        return CacheOnly(m["model"])
    t = {k: s[k] for k in ("base_url", "api", "context_length") if s[k] is not None}
    for k in ("base_url", "api"):        # a model on its own server and API (D-021)
        if m.get(k):
            t[k] = m[k]
    t.update(model=m["model"], think=m["think"], send_reasoning=m["send_reasoning"],
             max_tokens=s["think_max_tokens"] if m["think"] else s["max_tokens"],
             timeout=s["think_timeout"] if m["think"] else s["timeout"])
    if m.get("reasoning_effort"):        # gpt-oss on vLLM (openai API): D-021
        t["reasoning_effort"] = m["reasoning_effort"]
    return T.LMStudio(t, system=SYSTEM, fmt=answer_format([]), response_format=False, section="llm_labels")


def label(df, name, defs, s, m, client, out, limit):
    """Strengths (articles x frames; NaN where the model gave none) and failures."""
    codes = list(defs["frame"])
    if hasattr(client, "fmt"):
        client.fmt = answer_format(codes)
    note = s["notes"].get(m["note"], "") if m["note"] else ""
    users = [prompt(defs, a, b, s["chars"], note) for a, b in zip(df["title"], df["text"])]
    rows = [{"set": name, "doc_id": d, "title": t} for d, t in zip(df["doc_id"], df["title"])]
    answers, failures = T.label_all(rows, [(c, "") for c in codes], m["source"], client, out / "cache", s["chars"],
                                    limit=limit, concurrency=m["concurrency"], users=users, parse_fn=parse)
    for f in failures:
        f["source"] = m["source"]
    S = np.array([[a[c] if a else np.nan for c in codes] for a in answers], dtype=float)
    return S, failures


def vote(strengths, present_at, cut=None):
    """Combine the models (articles x frames, NaN where any model has no answer): present (0/1)
    and mean strength. cut None: majority (more than half the models give >= present_at); cut =
    per-frame totals: present when the models' added strengths reach the frame's total."""
    A = np.stack(list(strengths.values()))
    ok = ~np.isnan(A).any(axis=(0, 2))
    n = A.shape[0]
    if cut is None:
        present = ((A >= present_at).sum(0) * 2 > n).astype(float)
    else:
        present = (np.nan_to_num(A).sum(0) >= np.asarray(cut)[None, :]).astype(float)
    mean = A.mean(0)
    present[~ok], mean[~ok] = np.nan, np.nan
    return present, mean


# --------------------------------------------------------------------------- benchmark ----
def coder_labels(path, ids, codes):
    """The two individual coders' labels from Cook et al.'s dataset file (articles x frames), and
    each article's official split (train, dev, test)."""
    d = pd.read_csv(path, encoding="utf-8-sig").set_index("web_link")

    def mat(col):
        vals = d[col].reindex(ids).fillna("")
        return np.array([[c in str(v).split(",") for c in codes] for v in vals], dtype=int)
    split = d["dataset_splits"].reindex(ids).fillna("").astype(str).values if "dataset_splits" in d else \
        np.array([""] * len(ids))
    return mat("annotator_1"), mat("annotator_2"), split


def f1(P, Y):
    """Micro-F1 between two 0/1 matrices (symmetric)."""
    P, Y = P.astype(bool), Y.astype(bool)
    tot = P.sum() + Y.sum()
    return 2 * (P & Y).sum() / tot if tot else np.nan


def bench_rows(source, Y, S, P, c1, c2, codes):
    """Per frame and ALL: S = graded scores (for AUC), P = present (0/1). Rows with no answer are left out.
    f1_at_3: F1 when only strength 3 (for the vote: mean strength 3) counts as present."""
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(S).any(1)
    Y, S, P, c1, c2 = Y[ok], S[ok], P[ok].astype(int), c1[ok], c2[ok]
    P3 = (S >= 3).astype(int)
    rows = []
    for k, c in enumerate(codes):
        y, p = Y[:, k], P[:, k]
        tp, fp, fn = int((p & y).sum()), int((p & (1 - y)).sum()), int(((1 - p) & y).sum())
        rows.append({"source": source, "frame": c, "articles": int(len(y)), "coders_present": int(y.sum()),
                     "present": int(p.sum()),
                     "auc": roc_auc_score(y, S[:, k]) if 0 < y.sum() < len(y) and len(set(S[:, k])) > 1 else np.nan,
                     "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan,
                     "f1": f1(p, y), "f1_at_3": f1(P3[:, k], y),
                     "f1_vs_coder1": f1(p, c1[:, k]), "f1_vs_coder2": f1(p, c2[:, k])})
    tp, fp, fn = int((P & Y).sum()), int((P & (1 - Y)).sum()), int(((1 - P) & Y).sum())
    rows.append({"source": source, "frame": "ALL", "articles": int(len(Y)), "coders_present": int(Y.sum()),
                 "present": int(P.sum()), "auc": float(np.nanmean([r["auc"] for r in rows])),
                 "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan,
                 "f1": f1(P, Y), "f1_at_3": f1(P3, Y), "f1_vs_coder1": f1(P, c1), "f1_vs_coder2": f1(P, c2)})
    return rows


def human_bar(c1, c2, codes):
    rows = [{"source": "coder 1 vs coder 2", "frame": c, "f1": f1(c1[:, k], c2[:, k])} for k, c in enumerate(codes)]
    rows.append({"source": "coder 1 vs coder 2", "frame": "ALL", "f1": f1(c1, c2)})
    return rows


def error_overlap(Y, presents):
    """For each pair of models: the share of A's mistakes (present != coders) that B makes too."""
    rows = []
    for a, Pa in presents.items():
        for b, Pb in presents.items():
            if a == b:
                continue
            ok = ~(np.isnan(Pa).any(1) | np.isnan(Pb).any(1))
            ea, eb = Pa[ok] != Y[ok], Pb[ok] != Y[ok]
            rows.append({"model_a": a, "model_b": b, "mistakes_a": int(ea.sum()),
                         "shared_with_b": round(float((ea & eb).sum() / max(ea.sum(), 1)), 3)})
    return pd.DataFrame(rows, columns=["model_a", "model_b", "mistakes_a", "shared_with_b"])


# --------------------------------------------------------------------------------- check ----
def check_sample(path, df, P, codes, s):
    """check_per_frame of our articles per frame among those marked present; kept once marked."""
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if "correct" in old.columns and (old["correct"].str.strip() != "").any():
            log.info("check_sample.csv already holds your marks; left as it is (delete it for a new sample)")
            return
    rng = np.random.default_rng(s["seed"])
    rows = []
    for k, c in enumerate(codes):
        for i in rng.permutation(np.flatnonzero(P[:, k] == 1))[:s["check_per_frame"]]:
            rows.append({"frame": c, "doc_id": df.at[i, "doc_id"], "outlet": df.at[i, "outlet"],
                         "group": df.at[i, "group"], "title": df.at[i, "title"],
                         "text_start": re.sub(r"\s+", " ", df.at[i, "text"].replace(PLACEHOLDER, ""))[:300],
                         "other_frames": " ".join(codes[j] for j in np.flatnonzero(P[i] == 1) if j != k),
                         "correct": "", "note": ""})
    pd.DataFrame(rows, columns=["frame", "doc_id", "outlet", "group", "title", "text_start", "other_frames",
                                "correct", "note"]).to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------------- step ----
def run_llm_labels(cfg, clients=None, limit=None):
    """Label the run's dataset (news or cook, Plan D). clients: {source: callable} to use instead
    of LM Studio (tests)."""
    t0 = time.time()
    s = settings(cfg)
    defs_file = cfg.path(s["definitions_file"])
    defs = load_definitions(defs_file)
    codes = list(defs["frame"])
    out = cfg.step_dir("llm_labels")
    df = gather(cfg, s)
    name = cfg.dataset
    log.info("Models: %s; dataset: %s (%d articles); vote: %s", ", ".join(m["source"] for m in s["models"]),
             name, len(df), s["vote"])

    strengths, failures = {}, []
    for m in s["models"]:
        client = (clients or {}).get(m["source"]) or make_client(s, m)
        log.info("--- %s: %d articles", m["source"], len(df))
        S, f = label(df, name, defs, s, m, client, out, limit)
        strengths[m["source"]] = S
        failures += f
    pd.DataFrame(failures, columns=["source", "set", "doc_id", "title", "error"]).to_csv(
        out / "failures.csv", index=False, encoding="utf-8-sig")
    if failures:
        log.warning("%d answers missing (failures.csv); run the step again to retry them", len(failures))

    rows = []
    for m in s["models"]:
        part = pd.DataFrame(strengths[m["source"]], columns=codes)
        part.insert(0, "note", m["note"])
        part.insert(0, "think", m["think"])
        part.insert(0, "model", m["model"])
        part.insert(0, "outlet", df["outlet"].values)
        part.insert(0, "doc_id", df["doc_id"].values)
        rows.append(part)
    pd.concat(rows, ignore_index=True).to_csv(out / "labels.csv", index=False, encoding="utf-8-sig",
                                              float_format="%.0f")

    # cut-offs for the vote: fixed, or from the file the cut-off tool writes (tools/cutoffs; Plan D)
    voter_names = [m["source"] for m in s["models"] if m["vote"]]
    n_voters = len(voter_names)
    cut = None
    if s["vote"] == "mean" and n_voters:
        if s["cutoff"] == "fixed":
            cut = np.full(len(codes), int(np.ceil(s["mean_at"] * n_voters - 1e-9)))
            log.info("Cut-off: mean strength >= %g for every frame (total >= %d)", s["mean_at"], cut[0])
        else:
            cfile = cutoffs_file(cfg, s)
            if not cfile.exists():
                msg = (f"{cfile} is missing: fit the cut-offs with 'python tools/cutoffs/fit_cutoffs.py' "
                       "(from the cook run's labels.csv)")
                if name == "cook":
                    log.warning("%s; labels.csv is written, the vote is left out until then", msg)
                else:
                    raise RuntimeError(msg)
            else:
                cutoffs = pd.read_csv(cfile, encoding="utf-8-sig")
                if (cutoffs["models"].iloc[0] != " + ".join(voter_names) or list(cutoffs["frame"]) != codes
                        or (cutoffs["method"].iloc[0] if "method" in cutoffs else "share") != s["cutoff"]):
                    raise RuntimeError(f"{cfile.name} was fitted for other models, frames or method "
                                       f"({cutoffs['models'].iloc[0]}); refit it with tools/cutoffs/fit_cutoffs.py")
                cut = cutoffs["total_at"].values.astype(int)
                log.info("Cut-offs read from %s", cfile)
    vote_name = ("vote (majority)" if s["vote"] == "majority" else
                 f"vote (mean >= {s['mean_at']:g})" if s["cutoff"] == "fixed" else
                 "vote (mean, F1 cut-offs)" if s["cutoff"] == "f1" else "vote (mean, share cut-offs)")

    voters = {src: strengths[src] for src in voter_names}
    present = mean = None
    if voters and (s["vote"] == "majority" or cut is not None):
        present, mean = vote(voters, s["present_at"], cut if s["vote"] == "mean" else None)
        v = pd.DataFrame({"doc_id": df["doc_id"], "outlet": df["outlet"]})
        v["n_models"] = len(voters)
        for k, c in enumerate(codes):
            v[c] = present[:, k]
        for k, c in enumerate(codes):
            v[f"mean_{c}"] = mean[:, k]
        v.to_csv(out / "vote.csv", index=False, encoding="utf-8-sig", float_format="%.3g")

    info = {"dataset": name, "models": [m["source"] for m in s["models"]], "vote": vote_name,
            "failed": len(failures), "definitions_file_md5": hashlib.md5(defs_file.read_bytes()).hexdigest(),
            "settings": s}
    if cut is not None:
        info["cutoffs"] = dict(zip(codes, [int(c) for c in cut]))
        info["cutoffs_file"] = str(cutoffs_file(cfg, s))

    # benchmark against Cook's coders (cook dataset; with share cut-offs the all and train_dev rows
    # include the articles the cut-offs were fitted on; the test rows are the honest check)
    dataset_file = cfg.path(s["dataset_file"])
    if name == "cook" and dataset_file.exists():
        ids = list(df["doc_id"])
        ds = pd.read_csv(dataset_file, dtype=str, keep_default_na=False).drop_duplicates("web_link").set_index("web_link")
        Y = np.array([[c in [x.strip() for x in ds.at[d, "frames"].split(",")] for c in codes] for d in ids], dtype=int)
        c1, c2, split = coder_labels(dataset_file, ids, codes)
        presents = {src: np.where(np.isnan(S), np.nan, (S >= s["present_at"]).astype(float))
                    for src, S in strengths.items()}
        rows = []
        for part, sel in [("all", np.ones(len(ids), bool)), ("train_dev", np.isin(split, ["train", "dev"])),
                          ("test", split == "test")]:
            if not sel.any():
                continue
            before = len(rows)
            for src, S in strengths.items():
                rows += bench_rows(src, Y[sel], S[sel], np.nan_to_num(presents[src][sel]), c1[sel], c2[sel], codes)
            if n_voters > 1 and present is not None:
                rows += bench_rows(vote_name, Y[sel], mean[sel], np.nan_to_num(present[sel]), c1[sel], c2[sel], codes)
            rows += human_bar(c1[sel], c2[sel], codes)
            for r in rows[before:]:
                r["split"] = part
        bench = pd.DataFrame(rows)
        bench.insert(0, "split", bench.pop("split"))
        bench.round(4).to_csv(out / "benchmark.csv", index=False, encoding="utf-8-sig")
        error_overlap(Y, presents).to_csv(out / "error_overlap.csv", index=False, encoding="utf-8-sig")
        allrows = bench[(bench["frame"] == "ALL") & (bench["split"] == "all")].set_index("source")
        info["benchmark"] = allrows[["auc", "f1", "f1_vs_coder1", "f1_vs_coder2"]].round(4).to_dict("index")
        for src, r in allrows.iterrows():
            log.info("%-34s %s", src, "micro-F1 between the two coders %.3f (the human bar)" % r["f1"]
                     if src.startswith("coder") else
                     "mean AUC %.3f, micro-F1 %.3f; vs coder 1 / 2: %.3f / %.3f" %
                     (r["auc"], r["f1"], r["f1_vs_coder1"], r["f1_vs_coder2"]))

    # hand check of our labels (news, the vote)
    if name == "news" and present is not None:
        ok = ~np.isnan(present).any(1)
        check_sample(out / "check_sample.csv", df[ok].reset_index(drop=True), present[ok], codes, s)

    info["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Saved S4 (llm_labels, %s) to %s (%.1f min)", name, out, (time.time() - t0) / 60)
    return info

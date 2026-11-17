"""Step 8b (python run.py llm_frames): frame labels from a language model, and frame essences.
Experimental, next to step 8, which it does not change (docs/plans/08b_llm_frames.md).

Part 1  LABEL   A local language model (LM Studio, step 7's client) reads Cook et al.'s 14 frame
                definitions (resources/frames/frame_definitions.tsv: Table 1 word for word, with
                a Chinese translation) and an article (title and the first `chars` characters of
                the cleaned text), and gives every frame a strength: 0 absent, 1 mentioned, 2
                clearly used, 3 central. Done for the scored Cook articles and for a sample of
                ours (`sample_size`, equal per outlet). `think` switches the model's thinking on
                (a second run; both runs are kept side by side in the labels files).
Part 2  BENCHMARK  The strengths against the Cook coders: AUC and average precision per frame,
                and with "present" = strength >= `present_at`: precision, recall, F1, micro-F1
                (the paper: GPT-4o 0.560, fine-tuned XLM-R 0.719). Next to step 8's AUC.
Part 3  ESSENCES  For three label sets (cook_coders, cook_model, ours_model), every frame, axis
                and score (bias, intensity), in standard-deviation units:
                  d             frame articles minus the rest / pooled SD (as step 8)
                  joint         axis = baseline + sum of frame effects + residual, all frames in
                                one regression; effect / residual SD
                  joint_topics  the same with topic effects added (topic removed); one column
                                set per level in `topic_levels` (group, topic)
                  within_topic_d  d inside topic groups (step 8's)
                with bootstrap intervals, and per frame: how alike the versions are and how much
                of the joint essence survives the topics (strength ratio).
Part 4  SCORING Can the essences alone recover the frames? Cross-validated on the bias scores:
                essences learned on the training part; a held-out article's frame amounts found
                by fitting its standardized axis scores as baseline + amounts x essences
                (least squares; also with amounts >= 0); AUC of the amounts against the labels.
                Same splits: step 8's logistic regression per frame, the baseline.

Settings (config.yaml, section llm_frames): see config.yaml. LM Studio settings left empty are
taken from the topics section.

Output (output/08b_llm_frames/):
    labels_cook.csv, labels_ours.csv   per article and run (think_off, think_on): strength 0-3
                                       per frame
    benchmark.csv        per run and frame: the model against the coders, step 8's AUC beside it
    check_sample.csv     ours: check_per_frame articles per frame the model says are present;
                         mark correct (kept, with your marks, when the step runs again)
    essences.csv         per label set, frame, score and axis: d, joint, joint_topics_*,
                         within-topic d, bootstrap intervals
    essence_summary.csv  per label set, frame and score: correlations between the versions,
                         share of the essence kept with topics, strongest axes
    scoring.csv          per label set and frame: AUC of essence scoring (3 essences, with and
                         without amounts >= 0) and of logistic regression; the model's own AUC
    failures.csv, cache/, info.json
"""
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd

from .clean import PLACEHOLDER
from .common import log, read_jsonl_gz
from .frames import cohens_d, fit_logistic, within_topic_d
from . import topics as T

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


def prompt(defs, title, text, chars):
    lines = "\n".join(f"- {r.frame}（{r.name_en}／{r.name_zh}）\n  {r.definition_en}\n  {r.definition_zh}"
                      for r in defs.itertuples())
    body = re.sub(r"\s+", " ", (text or "").replace(PLACEHOLDER, "")).strip()[:chars]
    title = re.sub(r"\s+", " ", (title or "").replace(PLACEHOLDER, "")).strip()
    return (f"以下是 {len(defs)} 種新聞框架的定義（英文原文與中文翻譯）。一篇文章可以同時使用多種框架。"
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
    out = {}
    for c in codes:
        v = norm.get(re.sub(r"[^a-z]", "", c.lower()))
        if v is None:
            raise ValueError(f"no strength for {c}")
        try:
            v = int(round(float(v)))
        except (TypeError, ValueError):
            raise ValueError(f"strength for {c} is not a number: {v!r}") from None
        out[c] = min(3, max(0, v))
    return out


class FakeModel:
    """For the tests: strength 3 for every frame code found in the title line, 0 otherwise."""
    model = "fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, user, codes):
        self.calls += 1
        title = user.split("標題：", 1)[1].split("\n", 1)[0]
        if "FAIL" in title:
            return "not json"
        return json.dumps({c: 3 if c in title else 0 for c in codes})


# ------------------------------------------------------------------------------- data ----
def sample_ours(docs, n, seed):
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


def settings(cfg):
    f = cfg.get("llm_frames") or {}
    t = cfg.get("topics") or {}
    fr = cfg.get("frames") or {}
    s = {
        "definitions_file": f.get("definitions_file", "resources/frames/frame_definitions.tsv"),
        "backend": f.get("backend", "lmstudio"),
        "sets": list(f.get("sets", ["cook", "ours"])),
        "think": bool(f.get("think", False)),
        "chars": int(f.get("chars", 1500)),
        "max_tokens": int(f.get("max_tokens", 400)),
        "think_max_tokens": int(f.get("think_max_tokens", 8000)),
        "timeout": float(f.get("timeout", 300)),
        "think_timeout": float(f.get("think_timeout", 1200)),
        "concurrency": int(f.get("concurrency", t.get("concurrency", 3))),
        "sample_size": int(f.get("sample_size", 274)),
        "sample_seed": int(f.get("sample_seed", 42)),
        "present_at": int(f.get("present_at", 2)),
        "usable_frames": list(f.get("usable_frames") or []),
        "check_per_frame": int(f.get("check_per_frame", 10)),
        "topic_levels": list(f.get("topic_levels", ["group"])),
        "min_frame_articles": int(f.get("min_frame_articles", 5)),
        "bootstrap": int(f.get("bootstrap", 500)),
        "folds": int(f.get("folds", fr.get("folds", 5))),
        "repeats": int(f.get("repeats", fr.get("repeats", 5))),
        "inner_folds": int(fr.get("inner_folds", 5)),
        "C_grid": [float(c) for c in fr.get("C_grid", [0.003, 0.01, 0.03, 0.1, 0.3, 1.0])],
        "min_group_side": int(fr.get("min_group_side", 3)),
        "seed": int(f.get("seed", fr.get("seed", 42))),
        "n_jobs": int(f.get("n_jobs", fr.get("n_jobs", 1))),
    }
    for k in ("base_url", "model", "api", "context_length"):
        s[k] = f.get(k) if f.get(k) not in (None, "") else t.get(k)
    bad = [x for x in s["topic_levels"] if x not in ("group", "topic")]
    if bad:
        raise ValueError(f"llm_frames.topic_levels: {bad} (use group and/or topic)")
    if not set(s["sets"]) <= {"cook", "ours"}:
        raise ValueError("llm_frames.sets: use cook and/or ours")
    return s


def gather(cfg, s):
    """Scored Cook articles (rows as output/06_cook/docs.csv) and the sample of ours (rows as
    they appear in output/05_score/docs.csv): {set: DataFrame(doc_id, outlet, row, title, text,
    group, topic)}, row = the article's row in that step's bias.npy."""
    need = [(cfg.step_dir("cook") / f, "cook") for f in ("docs.csv", "labels.csv", "bias.npy", "articles.jsonl.gz")]
    need += [(cfg.step_dir("topics") / "topics.csv", "topics")]
    if "ours" in s["sets"]:
        need += [(cfg.step_dir("score") / f, "score") for f in ("docs.csv", "bias.npy")]
        need += [(cfg.step_dir("clean") / "articles.jsonl.gz", "clean")]
    for f, step in need:
        if not f.exists():
            raise RuntimeError(f"{f} is missing. Run 'python run.py {step}' first.")
    topics = pd.read_csv(cfg.step_dir("topics") / "topics.csv", encoding="utf-8-sig", keep_default_na=False)
    out = {}
    cook = pd.read_csv(cfg.step_dir("cook") / "docs.csv", encoding="utf-8-sig")[["doc_id"]]
    cook["row"] = np.arange(len(cook))
    text = {a["doc_id"]: a for a in read_jsonl_gz(cfg.step_dir("cook") / "articles.jsonl.gz")}
    cook["outlet"] = [text[d].get("outlet", "") for d in cook["doc_id"]]
    out["cook"] = cook
    if "ours" in s["sets"]:
        ours = pd.read_csv(cfg.step_dir("score") / "docs.csv", encoding="utf-8-sig")[["doc_id", "outlet"]]
        ours["row"] = np.arange(len(ours))
        ours = sample_ours(ours, s["sample_size"], s["sample_seed"]).reset_index(drop=True)
        want = set(ours["doc_id"])
        text.update({a["doc_id"]: a for a in read_jsonl_gz(cfg.step_dir("clean") / "articles.jsonl.gz")
                     if a["doc_id"] in want})
        out["ours"] = ours
    for name, df in out.items():
        df["title"] = [text[d].get("title") or "" for d in df["doc_id"]]
        df["text"] = [text[d].get("text") or "" for d in df["doc_id"]]
        tp = topics[topics["set"] == name].set_index("doc_id")
        df["group"] = df["doc_id"].map(tp["group"]).replace("", np.nan).fillna("other").astype(str)
        df["topic"] = df["doc_id"].map(tp["topic"]).replace("", np.nan).fillna("other").astype(str)
    return out


# --------------------------------------------------------------------------- labelling ----
def run_name(think):
    return "think_on" if think else "think_off"


def label_set(name, df, defs, s, model, out, limit):
    """Strengths for every article of one set (NaN where the model gave none)."""
    codes = list(defs["frame"])
    users = [prompt(defs, a, b, s["chars"]) for a, b in zip(df["title"], df["text"])]
    rows = [{"set": name, "doc_id": d, "title": t} for d, t in zip(df["doc_id"], df["title"])]
    key_model = f"{model.model}|{run_name(s['think'])}"
    answers, failures = T.label_all(rows, [(c, "") for c in codes], key_model, model, out / "cache", s["chars"],
                                    limit=limit, concurrency=s["concurrency"], users=users, parse_fn=parse)
    S = np.array([[a[c] if a else np.nan for c in codes] for a in answers], dtype=float)
    return S, failures


def save_labels(path, df, S, codes, run, extra=()):
    new = pd.DataFrame(S, columns=codes)
    new.insert(0, "run", run)
    for i, c in enumerate(("doc_id",) + tuple(extra)):
        new.insert(i, c, df[c].values)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        new = pd.concat([old[old["run"] != run], new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.0f")
    return new


# --------------------------------------------------------------------------- benchmark ----
def benchmark(Yc, S, codes, present_at):
    """The model's strengths S against the coders' labels Yc (rows with an answer only)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    ok = ~np.isnan(S).any(1)
    Yc, S = Yc[ok], S[ok]
    P = (S >= present_at).astype(int)
    rows = []
    for k, c in enumerate(codes):
        y, sc, p = Yc[:, k], S[:, k], P[:, k]
        both = 0 < y.sum() < len(y)
        tp, fp, fn = int((p & y).sum()), int((p & (1 - y)).sum()), int(((1 - p) & y).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        rows.append({"frame": c, "articles": int(len(y)), "coders_present": int(y.sum()),
                     "model_present": int(p.sum()),
                     "auc": roc_auc_score(y, sc) if both else np.nan,
                     "ap": average_precision_score(y, sc) if both else np.nan,
                     "precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / (prec + rec) if prec and rec and prec + rec else 0.0 if tp + fp + fn else np.nan,
                     "tp": tp, "fp": fp, "fn": fn})
    b = pd.DataFrame(rows)
    tp, fp, fn = b["tp"].sum(), b["fp"].sum(), b["fn"].sum()
    micro = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return b, {"articles": int(ok.sum()), "micro_f1": round(float(micro), 4),
               "macro_f1": round(float(b["f1"].mean()), 4), "mean_auc": round(float(b["auc"].mean()), 4),
               "micro_precision": round(float(tp / (tp + fp)), 4) if tp + fp else None,
               "micro_recall": round(float(tp / (tp + fn)), 4) if tp + fn else None}


# ---------------------------------------------------------------------------- essences ----
def dummies(labels, drop_first=True):
    names = sorted(set(labels))
    names = names[1:] if drop_first else names
    return (np.asarray(labels)[:, None] == np.asarray(names)[None, :]).astype(np.float64), names


def standardize(X, mu=None, sd=None):
    if mu is None:
        mu, sd = X.mean(0), X.std(0)
        sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd, mu, sd


def joint_fit(Z, Y, G=None):
    """Least squares of every axis (columns of Z) on an intercept, the frame labels Y and, if
    given, topic dummies G. Returns (intercept (axes,), frame effects (frames, axes), topic
    effects (topics, axes) or None, residual SD (axes,))."""
    n = len(Z)
    parts = [np.ones((n, 1)), Y.astype(np.float64)] + ([G] if G is not None and G.shape[1] else [])
    D = np.hstack(parts)
    beta = np.linalg.lstsq(D, Z, rcond=None)[0]
    resid = Z - D @ beta
    rsd = np.sqrt((resid ** 2).sum(0) / max(n - np.linalg.matrix_rank(D), 1))
    rsd = np.where(rsd == 0, 1.0, rsd)
    k = Y.shape[1]
    return beta[0], beta[1:1 + k], (beta[1 + k:] if len(parts) == 3 else None), rsd


def joint_effects(Z, Y, G=None):
    """Frame effects in residual-SD units, comparable with d."""
    _, E, _, rsd = joint_fit(Z, Y, G)
    return E / rsd


def essence_versions(X, Y, topic_dummies):
    """{version: (frames, axes)} for one sample: d, joint, joint_topics_<level>."""
    Z = standardize(X)[0]
    out = {"d": cohens_d(X, Y), "joint": joint_effects(Z, Y)}
    for lev, G in topic_dummies.items():
        out[f"joint_topics_{lev}"] = joint_effects(Z, Y, G)
    return out


def essences(X, Y, labels_by_level, groups, s, rng):
    """Every version with bootstrap intervals, and within-topic d."""
    Gs = {lev: dummies(lab)[0] for lev, lab in labels_by_level.items()}
    est = essence_versions(X, Y, Gs)
    n = len(Y)
    boots = {v: np.empty((s["bootstrap"],) + e.shape) for v, e in est.items()}
    for b in range(s["bootstrap"]):
        i = rng.integers(0, n, n)
        Gb = {lev: dummies(np.asarray(lab)[i])[0] for lev, lab in labels_by_level.items()}
        for v, e in essence_versions(X[i], Y[i], Gb).items():
            boots[v][b] = e
    ci = {v: np.nanpercentile(boots[v], [2.5, 97.5], axis=0) for v in est}
    wd, _ = within_topic_d(X, Y, groups, s["min_group_side"])
    return est, ci, wd


def topic_share(X, labels):
    """Share of the variance of the (standardized) axis scores explained by topic dummies alone,
    averaged over axes."""
    Z = standardize(X)[0]
    G, _ = dummies(labels)
    D = np.hstack([np.ones((len(Z), 1)), G])
    resid = Z - D @ np.linalg.lstsq(D, Z, rcond=None)[0]
    return float(1 - (resid ** 2).sum() / (Z ** 2).sum())


def _corr(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


# ----------------------------------------------------------------------------- scoring ----
def invert(Zte, base, E, nonneg):
    """Frame amounts for held-out articles: Zte - base ~ amounts @ E (E: frames x axes)."""
    R = Zte - base
    if not nonneg:
        return np.linalg.lstsq(E.T, R.T, rcond=None)[0].T
    from scipy.optimize import nnls
    return np.array([nnls(E.T, r)[0] for r in R])


def _score_repeat(X, Y, labels_by_level, s, r):
    """Out-of-fold scores of one repeat: {method: (articles, frames)}."""
    from sklearn.model_selection import KFold
    n, K = Y.shape
    levels = list(labels_by_level)
    methods = ["logistic", "contrast", "contrast_nonneg", "joint", "joint_nonneg"]
    methods += [f"joint_topics_{lev}{x}" for lev in levels for x in ("", "_nonneg")]
    out = {m: np.full((n, K), np.nan) for m in methods}
    for tr, te in KFold(s["folds"], shuffle=True, random_state=s["seed"] + r).split(X):
        Ztr, mu, sd = standardize(X[tr])
        Zte = standardize(X[te], mu, sd)[0]
        Ytr = Y[tr]
        for k in range(K):
            y = Ytr[:, k]
            if min(y.sum(), len(y) - y.sum()) >= 2:
                m = fit_logistic(Ztr, y, s["C_grid"], s["inner_folds"], s["seed"] + r)
                out["logistic"][te, k] = m.decision_function(Zte)
        pos, neg = Ytr.sum(0), len(tr) - Ytr.sum(0)
        with np.errstate(invalid="ignore"):
            Ec = (Ytr.T @ Ztr) / pos[:, None] - ((1 - Ytr).T @ Ztr) / neg[:, None]
        Ec = np.nan_to_num(Ec)
        b0, Ej, _, _ = joint_fit(Ztr, Ytr)
        sigs = {"contrast": (np.zeros(Ztr.shape[1]), Ec), "joint": (b0, Ej)}
        for lev in levels:
            lab = np.asarray(labels_by_level[lev])
            G, names = dummies(lab[tr])
            bt, Et, Tt, _ = joint_fit(Ztr, Ytr, G)
            Gte = (lab[te][:, None] == np.asarray(names)[None, :]).astype(np.float64)
            base = bt + (Gte @ Tt if Tt is not None else 0)
            sigs[f"joint_topics_{lev}"] = (base, Et)
        for name, (base, E) in sigs.items():
            out[name][te] = invert(Zte, base, E, False)
            out[f"{name}_nonneg"][te] = invert(Zte, base, E, True)
    return out


def scoring(X, Y, labels_by_level, s):
    """Mean AUC over repeats per method and frame: {method: (frames,)}."""
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score
    reps = Parallel(n_jobs=s["n_jobs"])(delayed(_score_repeat)(X, Y, labels_by_level, s, r)
                                        for r in range(s["repeats"]))
    res = {}
    for m in reps[0]:
        auc = np.full((len(reps), Y.shape[1]), np.nan)
        for r, rep in enumerate(reps):
            for k in range(Y.shape[1]):
                sc = rep[m][:, k]
                if 0 < Y[:, k].sum() < len(Y) and not np.isnan(sc).any():
                    auc[r, k] = roc_auc_score(Y[:, k], sc)
        res[m] = np.nanmean(auc, axis=0) if not np.isnan(auc).all() else np.full(Y.shape[1], np.nan)
    return res


# -------------------------------------------------------------------------------- step ----
def check_sample(path, df, S, codes, s, rng_seed):
    """check_per_frame articles per (usable) frame among the sample's articles the model marks
    present; kept as it is once it holds marks."""
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if "correct" in old.columns and (old["correct"].str.strip() != "").any():
            log.info("check_sample.csv already holds your marks; left as it is (delete it for a new sample)")
            return
    use = [c for c in codes if not s["usable_frames"] or c in s["usable_frames"]]
    rows = []
    rng = np.random.default_rng(rng_seed)
    for c in use:
        k = codes.index(c)
        idx = np.flatnonzero(S[:, k] >= s["present_at"])
        for i in rng.permutation(idx)[:s["check_per_frame"]]:
            rows.append({"frame": c, "strength": int(S[i, k]), "doc_id": df.at[i, "doc_id"],
                         "outlet": df.at[i, "outlet"], "group": df.at[i, "group"], "title": df.at[i, "title"],
                         "text_start": re.sub(r"\s+", " ", df.at[i, "text"].replace(PLACEHOLDER, ""))[:300],
                         "other_frames": " ".join(codes[j] for j in np.flatnonzero(S[i] >= s["present_at"]) if j != k),
                         "correct": "", "note": ""})
    pd.DataFrame(rows, columns=["frame", "strength", "doc_id", "outlet", "group", "title", "text_start",
                                "other_frames", "correct", "note"]).to_csv(path, index=False, encoding="utf-8-sig")


def run_llm_frames(cfg, model=None, limit=None):
    t0 = time.time()
    s = settings(cfg)
    run = run_name(s["think"])
    defs_file = cfg.path(s["definitions_file"])
    defs = load_definitions(defs_file)
    codes = list(defs["frame"])
    out = cfg.step_dir("llm_frames")
    data = gather(cfg, s)
    labels = pd.read_csv(cfg.step_dir("cook") / "labels.csv", encoding="utf-8-sig")
    missing = [c for c in codes if c not in labels.columns]
    if missing:
        raise RuntimeError(f"{defs_file.name}: frames not in output/06_cook/labels.csv: {missing}")
    Yc = labels[codes].values.astype(int)

    # ---- part 1: labels
    if model is None:
        if s["backend"] == "fake":
            model = FakeModel()
        else:
            t = {k: s[k] for k in ("base_url", "model", "api", "context_length") if s[k] is not None}
            t.update(think=s["think"], max_tokens=s["think_max_tokens"] if s["think"] else s["max_tokens"],
                     timeout=s["think_timeout"] if s["think"] else s["timeout"])
            model = T.LMStudio(t, system=SYSTEM, fmt=answer_format(codes), response_format=False,
                               section="llm_frames")
    log.info("Run %s; sets %s; %d frames; %d characters of text", run, ", ".join(s["sets"]), len(codes), s["chars"])
    strengths, failures = {}, []
    for name in s["sets"]:
        df = data[name]
        log.info("--- %s: %d articles", name, len(df))
        S, f = label_set(name, df, defs, s, model, out, limit)
        failures += f
        strengths[name] = S
        save_labels(out / f"labels_{name}.csv", df, S, codes, run, extra=() if name == "cook" else ("outlet",))
    pd.DataFrame(failures, columns=["set", "doc_id", "title", "error"]).to_csv(
        out / "failures.csv", index=False, encoding="utf-8-sig")
    if failures:
        log.warning("%d articles got no answer (failures.csv); run the step again to retry them", len(failures))

    info = {"run": run, "model": model.model, "definitions_file_md5": hashlib.md5(defs_file.read_bytes()).hexdigest(),
            "prompt_example_md5": hashlib.md5(prompt(defs, "", "", s["chars"]).encode("utf-8")).hexdigest(),
            "settings": s, "failed": len(failures)}

    # ---- part 2: benchmark (every run in labels_cook.csv), with step 8's AUC
    lc = out / "labels_cook.csv"
    if lc.exists():
        allc = pd.read_csv(lc, encoding="utf-8-sig")
        step8 = {}
        ev = cfg.step_dir("frames") / "evaluation.csv"
        if ev.exists():
            e = pd.read_csv(ev, encoding="utf-8-sig")
            step8 = e[e["feature_set"] == "axes_bias"].set_index("frame")["auc_mean"].to_dict()
        bench, summ = [], {}
        for r, g in allc.groupby("run"):
            g = g.set_index("doc_id").reindex(data["cook"]["doc_id"])
            b, sm = benchmark(Yc, g[codes].values.astype(float), codes, s["present_at"])
            b.insert(0, "run", r)
            b["step8_axes_auc"] = b["frame"].map(step8)
            bench.append(b)
            summ[r] = sm
            log.info("Benchmark %s on %d articles: mean AUC %.3f, micro-F1 %.3f (paper: GPT-4o 0.560, XLM-R 0.719); "
                     "step 8's axes: mean AUC %s", r, sm["articles"], sm["mean_auc"], sm["micro_f1"],
                     f"{np.mean(list(step8.values())):.3f}" if step8 else "-")
        bdf = pd.concat(bench, ignore_index=True)
        allrow = [{"run": r, "frame": "ALL (micro-F1, mean AUC)", "articles": sm["articles"], "auc": sm["mean_auc"],
                   "precision": sm["micro_precision"], "recall": sm["micro_recall"], "f1": sm["micro_f1"],
                   "step8_axes_auc": round(float(np.mean(list(step8.values()))), 4) if step8 else np.nan}
                  for r, sm in summ.items()]
        pd.concat([bdf, pd.DataFrame(allrow)], ignore_index=True).round(4).to_csv(
            out / "benchmark.csv", index=False, encoding="utf-8-sig")
        info["benchmark"] = summ

    # ---- check sample of ours
    if "ours" in strengths:
        df, S = data["ours"], strengths["ours"]
        ok = ~np.isnan(S).any(1)
        check_sample(out / "check_sample.csv", df[ok].reset_index(drop=True), S[ok], codes, s, s["seed"])

    # ---- parts 3 and 4: essences and scoring for each label set
    sets = {}
    Bc = np.load(cfg.step_dir("cook") / "bias.npy").astype(np.float64)
    Ic = np.load(cfg.step_dir("cook") / "intensity.npy").astype(np.float64)
    sets["cook_coders"] = (data["cook"], Yc, Bc, Ic)
    if "cook" in strengths:
        S = strengths["cook"]
        ok = ~np.isnan(S).any(1)
        sets["cook_model"] = (data["cook"][ok].reset_index(drop=True), (S[ok] >= s["present_at"]).astype(int),
                              Bc[ok], Ic[ok])
    if "ours" in strengths:
        S = strengths["ours"]
        ok = ~np.isnan(S).any(1)
        df = data["ours"][ok].reset_index(drop=True)
        Bo = np.load(cfg.step_dir("score") / "bias.npy", mmap_mode="r")
        Io = np.load(cfg.step_dir("score") / "intensity.npy", mmap_mode="r")
        sets["ours_model"] = (df, (S[ok] >= s["present_at"]).astype(int),
                              np.asarray(Bo[df["row"].values], dtype=np.float64),
                              np.asarray(Io[df["row"].values], dtype=np.float64))
    axes = pd.read_csv(cfg.step_dir("cook") / "axes.csv", dtype=str, encoding="utf-8-sig").fillna("")
    rng = np.random.default_rng(s["seed"])
    ess_rows, sum_rows, score_rows = [], [], []
    info["label_sets"] = {}
    for lname, (df, Y, B, I) in sets.items():
        keep = Y.sum(0) >= s["min_frame_articles"]
        fr = [c for c, k in zip(codes, keep) if k]
        if len(fr) < len(codes):
            log.info("%s: frames with fewer than %d articles left out: %s", lname, s["min_frame_articles"],
                     ", ".join(c for c, k in zip(codes, keep) if not k))
        Yk = Y[:, keep]
        lab = {lev: df[lev].values for lev in s["topic_levels"]}
        info["label_sets"][lname] = {"articles": int(len(Y)), "frames_used": fr,
                                     "articles_per_frame": dict(zip(codes, Y.sum(0).tolist())),
                                     "topic_variance_share": {lev: round(topic_share(B, v), 3) for lev, v in lab.items()}}
        if not fr:
            continue
        t1 = time.time()
        for score, X in (("bias", B), ("intensity", I)):
            est, ci, wd = essences(X, Yk, lab, df["group"].values, s, rng)
            versions = list(est)
            for k, f in enumerate(fr):
                for j, a in axes.iterrows():
                    row = {"label_set": lname, "frame": f, "score": score, "axis_id": a["axis_id"],
                           "left": a["left"], "right": a["right"], "n_frame": int(Yk[:, k].sum())}
                    for v in versions:
                        row[v] = est[v][k, j]
                        row[f"{v}_low"], row[f"{v}_high"] = ci[v][0, k, j], ci[v][1, k, j]
                    row["within_topic_d"] = wd[k, j]
                    ess_rows.append(row)
                sr = {"label_set": lname, "frame": f, "score": score, "n_frame": int(Yk[:, k].sum()),
                      "corr_d_joint": _corr(est["d"][k], est["joint"][k])}
                for lev in s["topic_levels"]:
                    jt = est[f"joint_topics_{lev}"][k]
                    sr[f"corr_joint_topics_{lev}"] = _corr(est["joint"][k], jt)
                    sr[f"kept_topics_{lev}"] = float(np.linalg.norm(jt) / np.linalg.norm(est["joint"][k])) \
                        if np.linalg.norm(est["joint"][k]) else np.nan
                sr["corr_d_within_topic_d"] = _corr(est["d"][k], wd[k])
                for v in versions:
                    j = int(np.nanargmax(np.abs(est[v][k])))
                    sr[f"top_{v}"] = f"{axes.at[j, 'axis_id']} {est[v][k, j]:+.2f}"
                sum_rows.append(sr)
        res = scoring(B, Yk, lab, s)
        S_model = strengths.get("cook") if lname == "cook_coders" else None
        for k, f in enumerate(fr):
            row = {"label_set": lname, "frame": f, "n_frame": int(Yk[:, k].sum())}
            row.update({f"auc_{m}": v[k] for m, v in res.items()})
            if S_model is not None:
                from sklearn.metrics import roc_auc_score
                ok = ~np.isnan(S_model[:, codes.index(f)])
                row["auc_llm_strength"] = roc_auc_score(Yk[ok, k], S_model[ok, codes.index(f)])
            score_rows.append(row)
        means = {m: round(float(np.nanmean(v)), 4) for m, v in res.items()}
        info["label_sets"][lname]["mean_scoring_auc"] = means
        log.info("%s (%d articles, %d frames): mean AUC logistic %.3f; essence scoring contrast %.3f, joint %.3f%s "
                 "(%.1f min)", lname, len(Y), len(fr), means["logistic"], means["contrast"], means["joint"],
                 "".join(f", joint with topics ({lev}) {means[f'joint_topics_{lev}']:.3f}" for lev in s["topic_levels"]),
                 (time.time() - t1) / 60)
    pd.DataFrame(ess_rows).round(4).to_csv(out / "essences.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sum_rows).round(3).to_csv(out / "essence_summary.csv", index=False, encoding="utf-8-sig")
    sc = pd.DataFrame(score_rows)
    if len(sc):
        mean = sc.groupby("label_set", sort=False).mean(numeric_only=True).reset_index()
        mean["frame"] = "MEAN"
        sc = pd.concat([sc, mean[sc.columns]], ignore_index=True)
    sc.round(4).to_csv(out / "scoring.csv", index=False, encoding="utf-8-sig")
    info["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Saved step 8b to %s (%.1f min)", out, (time.time() - t0) / 60)
    return info

"""Step 8-2 (python run.py frames): can microframes tell which frames an article uses?
(docs: roadmap, Plan 8, step 8-2)

Each frame's ESSENCE is the mean difference of the standardized axis scores between articles with
the frame and those without (reported as Cohen's d). Articles are scored by WEIGHTED PROJECTION:

    frame score = essence . inverse(Sigma) . the article's standardized axis scores

Sigma is how the axes vary and co-vary apart from framing: the Ledoit-Wolf covariance of what is
left of the standardized scores after regressing them on all the frame labels. Its inverse turns
the essence into detection weights: axes that are noisy, or that repeat their neighbours, count
for less. A frame is marked present when its score passes the frame's cut-off; by default the
cut-off matches frame share (on out-of-fold scores of the training articles, the share of articles
marked equals the share that use the frame). Frames with fewer than `min_articles` training
articles on either side get no essence.

Labels: Cook's articles with the coders' final labels; our labelled sample with the language
models' labels (step 8-1, vote_ours.csv; unchecked until the hand check is done).

Evaluated in three designs, each against baselines scored the same way:
    A  Cook's train + dev articles -> Cook's test articles (coders' labels): how well microframes
       recover frames as humans define them; comparable with Cook et al.
    B  our labelled sample, k-fold (model labels): how well it works on Taiwanese news
    C  all Cook articles -> our labelled sample: whether a Cook-trained model carries over
Baselines: topic group only (step 7); `random_sets` sets of random word-pair axes built like ours;
the article's average word vector. Bootstrap intervals over the test articles. An optional
learning curve (design A) shows whether more labelled articles would help.

The halves are compared before pooling: each frame's d across the axes, learned from Cook alone
and from ours alone, correlated (with a bootstrap interval), and the overlap of their strongest
axes. Frames with fewer than `compare_min` articles with the frame in a half are flagged thin.

Described on Cook's articles with the coders' labels as in step 8 (d with bootstrap intervals,
within-topic d, label-shuffle q values, words driving the lean, the hand check), so the marks in
profile_check.csv carry over; frame_profiles.csv adds d on ours, d pooled and the detection
weights of the final model.

Final model for step 9: Cook (coders) + ours (models) pooled; a Cook-coders-only model is kept
for the robustness check in step 10. Saved: standardization, essences, detection weights,
cut-offs, frame shares, and the training articles' out-of-fold scores with their labels (for the
probabilities added in step 9).

Output (output/08_frames/):
    evaluation.csv      per design, feature set and frame (+ ALL): AUC, average precision,
                        precision, recall, F1 (ALL: mean AUC and micro-F1 with intervals)
    random_axes.csv     per design: mean AUC of our axes and of every random axis set
    halves.csv          per frame: articles with the frame per half, thin, d correlation with
                        interval, overlap of the top_k axes
    learning_curve.csv  design A: mean AUC and micro-F1 by share of training articles used
    frame_profiles.csv, frame_words.csv, profile_check.csv (kept once marked)
    models/pooled.npz + .json, models/cook_coders.npz + .json
    info.json
"""
import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .common import log, read_jsonl_gz

DESIGNS = {"A": "Cook train+dev -> Cook test (coders)", "B": "ours, k-fold (models)",
           "C": "Cook -> ours (coders -> models)"}
THRESHOLDS = ("share", "best_f1", "false_alarm", "precision")


# ------------------------------------------------------------------------------ data ----
def load_cook(cfg, s):
    cook = cfg.step_dir("cook")
    for f in ("bias.npy", "intensity.npy", "docs.csv", "labels.csv", "axes.csv", "articles.jsonl.gz"):
        if not (cook / f).exists():
            raise RuntimeError(f"output/06_cook/{f} is missing. Run 'python run.py cook' first.")
    tfile = cfg.step_dir("topics") / "topics.csv"
    if not tfile.exists():
        raise RuntimeError("No topics yet. Run 'python run.py topics' first.")
    docs = pd.read_csv(cook / "docs.csv", encoding="utf-8-sig")
    labels = pd.read_csv(cook / "labels.csv", encoding="utf-8-sig")
    if list(labels["doc_id"]) != list(docs["doc_id"]):
        raise RuntimeError("labels.csv and docs.csv disagree; rerun 'python run.py cook'")
    frames = [c for c in labels.columns if c != "doc_id"]
    split = np.array([""] * len(docs), dtype=object)
    dfile = cfg.path(s["dataset_file"])
    if dfile.exists():
        d = pd.read_csv(dfile, encoding="utf-8-sig").set_index("web_link")
        if "dataset_splits" in d:
            split = d["dataset_splits"].reindex(docs["doc_id"]).fillna("").astype(str).values
    if not (split == "test").any():
        log.warning("Cook's official split not found in %s: design A is skipped", dfile)
    return {"docs": docs, "frames": frames, "Y": labels[frames].values.astype(int),
            "B": np.load(cook / "bias.npy").astype(np.float64),
            "I": np.load(cook / "intensity.npy").astype(np.float64),
            "groups": _groups(tfile, "cook", docs["doc_id"]), "split": split,
            "axes": pd.read_csv(cook / "axes.csv", dtype=str, encoding="utf-8-sig").fillna("")}


def load_ours(cfg, s, frames):
    """Our labelled sample: the rows of vote_ours.csv with a label for every frame."""
    vfile = cfg.path(s["ours_labels"]) if s["ours_labels"] else cfg.step_dir("llm_labels") / "vote_ours.csv"
    score = cfg.step_dir("score")
    if not vfile.exists():
        raise RuntimeError(f"{vfile} is missing. Run 'python run.py llm_labels' with ours in its sets first.")
    for f in ("docs.csv", "bias.npy", "intensity.npy"):
        if not (score / f).exists():
            raise RuntimeError(f"output/05_score/{f} is missing. Run 'python run.py score' first.")
    v = pd.read_csv(vfile, encoding="utf-8-sig")
    missing = [f for f in frames if f not in v.columns]
    if missing:
        raise RuntimeError(f"{vfile.name} has no labels for {missing}")
    v = v[v[frames].notna().all(axis=1)].reset_index(drop=True)
    sdocs = pd.read_csv(score / "docs.csv", encoding="utf-8-sig")
    pos = pd.Series(np.arange(len(sdocs)), index=sdocs["doc_id"])
    if not v["doc_id"].isin(pos.index).all():
        raise RuntimeError(f"{vfile.name} has articles that step 5 did not score; rerun 'python run.py llm_labels'")
    rows = pos.loc[v["doc_id"]].values
    return {"docs": v[["doc_id", "outlet"]], "rows": rows, "Y": v[frames].values.astype(int),
            "B": np.load(score / "bias.npy")[rows].astype(np.float64),
            "I": np.load(score / "intensity.npy")[rows].astype(np.float64),
            "groups": _groups(cfg.step_dir("topics") / "topics.csv", "ours", v["doc_id"])}


def _groups(tfile, name, ids):
    t = pd.read_csv(tfile, encoding="utf-8-sig", keep_default_na=False)
    t = t[t["set"] == name].set_index("doc_id")
    return pd.Series(ids).map(t["group"]).replace("", np.nan).fillna("other").astype(str).values


def cook_counts(cfg, docs, vocab):
    """Article x vocabulary-word counts of the scored Cook articles (rows as docs.csv)."""
    index = {w: i for i, w in enumerate(vocab)}
    toks = {a["doc_id"]: a["tokens"] for a in read_jsonl_gz(cfg.step_dir("cook") / "articles.jsonl.gz")}
    rows, cols, vals = [], [], []
    for r, d in enumerate(docs["doc_id"]):
        c = Counter(index[w] for w in toks[d] if w in index)
        rows += [r] * len(c)
        cols += list(c)
        vals += list(c.values())
    return sp.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(len(docs), len(vocab)))


def ours_counts(cfg, rows):
    """Our articles' word counts from step 4 (rows as output/05_score/docs.csv)."""
    f = cfg.step_dir("embed") / "doc_term.npz"
    if not f.exists():
        raise RuntimeError("output/04_embed/doc_term.npz is missing. Run 'python run.py embed' first.")
    return sp.load_npz(f).tocsr()[rows].astype(np.float64)


def random_pair_bias(W, F, n_axes, seed):
    """Bias of every article on n_axes random word-pair axes (unit right-minus-left vectors)."""
    rng = np.random.default_rng(seed)
    pairs = np.array([rng.choice(W.shape[0], size=2, replace=False) for _ in range(n_axes)])  # two different words
    A = W[pairs[:, 1]] - W[pairs[:, 0]]
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    n = np.maximum(np.asarray(F.sum(axis=1)).ravel(), 1e-12)
    return np.asarray(F @ (W @ A.T)) / n[:, None]


def mean_vectors(W, F):
    n = np.maximum(np.asarray(F.sum(axis=1)).ravel(), 1e-12)
    return np.asarray(F @ W) / n[:, None]


def one_hot(groups, names):
    return (np.asarray(groups)[:, None] == np.asarray(names)[None, :]).astype(np.float64)


# ---------------------------------------------------------------------------- method ----
class Projection:
    """Mean-difference essences and weighted projection, fitted on training articles only."""

    def fit(self, X, Y, min_articles=5):
        from sklearn.covariance import LedoitWolf
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = (X - self.mu) / self.sd
        pos, neg = Y.sum(0), (1 - Y).sum(0)
        self.ok = (pos >= min_articles) & (neg >= min_articles)
        self.E = (Y.T @ Z) / np.maximum(pos, 1)[:, None] - ((1 - Y).T @ Z) / np.maximum(neg, 1)[:, None]
        self.E[~self.ok] = 0.0
        D = np.hstack([np.ones((len(Z), 1)), Y])
        resid = Z - D @ np.linalg.lstsq(D, Z, rcond=None)[0]
        self.precision = np.linalg.inv(LedoitWolf().fit(resid).covariance_)
        self.W = self.E @ self.precision           # detection weights (frames x features)
        return self

    def score(self, X):
        S = ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd) @ self.W.T
        S[:, ~self.ok] = np.nan
        return S


def oof_scores(X, Y, folds, seed, min_articles):
    """Out-of-fold projection scores of the training articles (for the cut-offs)."""
    from sklearn.model_selection import KFold
    S = np.full(Y.shape, np.nan)
    for a, b in KFold(min(folds, len(Y)), shuffle=True, random_state=seed).split(X):
        S[b] = Projection().fit(X[a], Y[a], min_articles).score(X[b])
    return S


def cutoffs(S, Y, rule, precision_target=0.7, false_alarm=0.05):
    """One cut-off per frame from (out-of-fold) training scores; NaN where a frame has no score."""
    out = np.full(Y.shape[1], np.nan)
    for k in range(Y.shape[1]):
        ok = ~np.isnan(S[:, k])
        s, y = S[ok, k], Y[ok, k]
        if not len(s) or y.sum() == 0:
            continue
        if rule == "share":
            out[k] = np.quantile(s, 1 - y.mean())
        elif rule == "false_alarm":
            out[k] = np.quantile(s[y == 0], 1 - false_alarm) if (y == 0).any() else np.inf
        else:
            ts = np.unique(s)
            if rule == "best_f1":
                f = [2 * ((s >= t) & (y == 1)).sum() / ((s >= t).sum() + y.sum()) for t in ts]
                out[k] = ts[int(np.argmax(f))]
            else:   # precision: the lowest cut-off with at least 3 marked and precision >= target
                out[k] = next((t for t in ts if (s >= t).sum() >= 3 and y[s >= t].mean() >= precision_target),
                              np.inf)
    return out


def fit_full(X, Y, s, seed):
    """The model on all of X and its cut-offs from out-of-fold training scores."""
    model = Projection().fit(X, Y, s["min_articles"])
    S_oof = oof_scores(X, Y, s["inner_folds"], seed, s["min_articles"])
    return model, cutoffs(S_oof, Y, s["threshold"], s["precision_target"], s["false_alarm"]), S_oof


def present(S, cut):
    with np.errstate(invalid="ignore"):
        return (S >= cut[None, :]) & ~np.isnan(S)


# ------------------------------------------------------------------------ evaluation ----
def f1_score(P, Y):
    P, Y = P.astype(bool), Y.astype(bool)
    tot = P.sum() + Y.sum()
    return 2 * (P & Y).sum() / tot if tot else np.nan


def mean_auc(Y, S):
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(Y[:, k], S[:, k]) for k in range(Y.shape[1])
         if 0 < Y[:, k].sum() < len(Y) and not np.isnan(S[:, k]).any()]
    return float(np.mean(a)) if a else np.nan


def evaluate(Y, S, P, rng, n_boot):
    """Per frame and ALL. ALL: mean AUC over frames, micro precision/recall/F1, and bootstrap
    intervals over the test articles for mean AUC and micro-F1."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for k in range(Y.shape[1]):
        y, s, p = Y[:, k], S[:, k], P[:, k]
        has = 0 < y.sum() < len(y) and not np.isnan(s).any()
        tp = int((p & (y == 1)).sum())
        rows.append({"articles": len(y), "with_frame": int(y.sum()), "marked": int(p.sum()),
                     "auc": roc_auc_score(y, s) if has else np.nan,
                     "ap": average_precision_score(y, s) if has else np.nan,
                     "precision": tp / p.sum() if p.sum() else np.nan,
                     "recall": tp / y.sum() if y.sum() else np.nan, "f1": f1_score(p, y)})
    tp = int((P & (Y == 1)).sum())
    a_lo = a_hi = f_lo = f_hi = np.nan
    if n_boot:
        aa, ff = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(Y), len(Y))
            aa.append(mean_auc(Y[i], S[i]))
            ff.append(f1_score(P[i], Y[i]))
        a_lo, a_hi = np.nanpercentile(aa, [2.5, 97.5])
        f_lo, f_hi = np.nanpercentile(ff, [2.5, 97.5])
    rows.append({"articles": len(Y), "with_frame": int(Y.sum()), "marked": int(P.sum()),
                 "auc": np.nanmean([r["auc"] for r in rows]), "ap": np.nanmean([r["ap"] for r in rows]),
                 "precision": tp / P.sum() if P.sum() else np.nan, "recall": tp / Y.sum() if Y.sum() else np.nan,
                 "f1": f1_score(P, Y), "auc_low": a_lo, "auc_high": a_hi, "f1_low": f_lo, "f1_high": f_hi})
    return rows


def run_design(design, Xc, Xo, C, O, s, seed, scores_only=False):
    """(Y_test, scores, present) of one design for one feature set (Xc: Cook rows, Xo: ours)."""
    from sklearn.model_selection import KFold
    if design == "A":
        tr, te = np.isin(C["split"], ["train", "dev"]), C["split"] == "test"
        Ytr, Yte, Xtr, Xte = C["Y"][tr], C["Y"][te], Xc[tr], Xc[te]
    elif design == "C":
        Ytr, Yte, Xtr, Xte = C["Y"], O["Y"], Xc, Xo
    else:
        Y = O["Y"]
        S, P = np.full(Y.shape, np.nan), np.zeros(Y.shape, bool)
        for a, b in KFold(s["cv_folds"], shuffle=True, random_state=seed).split(Xo):
            if scores_only:
                S[b] = Projection().fit(Xo[a], Y[a], s["min_articles"]).score(Xo[b])
            else:
                m, cut, _ = fit_full(Xo[a], Y[a], s, seed)
                S[b] = m.score(Xo[b])
                P[b] = present(S[b], cut)
        return Y, S, P
    if scores_only:
        return Yte, Projection().fit(Xtr, Ytr, s["min_articles"]).score(Xte), None
    m, cut, _ = fit_full(Xtr, Ytr, s, seed)
    S = m.score(Xte)
    return Yte, S, present(S, cut)


def designs_available(C, O, s):
    out = []
    for d in s["designs"]:
        if d == "A" and not (C["split"] == "test").any():
            continue
        if d in ("B", "C") and O is None:
            continue
        out.append(d)
    return out


# -------------------------------------------------------------------------- describe ----
def cohens_d(X, Y):
    """Standardized mean difference for every frame (columns of Y) and feature (columns of X):
    array (frames, features). Pooled standard deviation; 0 where a side is empty or flat."""
    Y = Y.astype(np.float64)
    n1 = Y.sum(0)[:, None]
    n0 = (1 - Y).sum(0)[:, None]
    s1, s0 = Y.T @ X, (1 - Y).T @ X
    q1, q0 = Y.T @ (X * X), (1 - Y).T @ (X * X)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1, m0 = s1 / n1, s0 / n0
        v1 = (q1 - n1 * m1 ** 2) / (n1 - 1)
        v0 = (q0 - n0 * m0 ** 2) / (n0 - 1)
        sd = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2))
        d = (m1 - m0) / sd
    return np.nan_to_num(d)


def within_topic_d(X, Y, groups, min_side):
    """d inside each topic group with at least min_side articles on each side, averaged with
    weights n1*n0/(n1+n0). Returns (d array (frames, features), groups used per frame)."""
    num = np.zeros((Y.shape[1], X.shape[1]))
    den = np.zeros((Y.shape[1], 1))
    used = np.zeros(Y.shape[1], dtype=int)
    for g in sorted(set(groups)):
        m = groups == g
        Yg = Y[m]
        n1, n0 = Yg.sum(0), (1 - Yg).sum(0)
        ok = (n1 >= min_side) & (n0 >= min_side)
        if not ok.any():
            continue
        dg = cohens_d(X[m], Yg)
        w = np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1), 0.0)[:, None]
        num += w * dg
        den += w
        used += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan), used


def bh(p):
    """Benjamini-Hochberg q values for one row of p values."""
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def describe(X, Y, groups, s, rng):
    """d, bootstrap interval and top-k share, within-topic d, permutation p and q.
    Every array is (frames, features)."""
    d = cohens_d(X, Y)
    wd, used = within_topic_d(X, Y, groups, s["min_group_side"])
    n = len(Y)
    boots = np.empty((s["bootstrap"],) + d.shape)
    for b in range(s["bootstrap"]):
        i = rng.integers(0, n, n)
        boots[b] = cohens_d(X[i], Y[i])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    k = min(s["top_k"], X.shape[1])
    top = np.zeros_like(d)
    for b in range(s["bootstrap"]):
        idx = np.argsort(-np.abs(boots[b]), axis=1)[:, :k]
        np.put_along_axis(top, idx, np.take_along_axis(top, idx, 1) + 1, 1)
    top /= max(s["bootstrap"], 1)
    exceed = np.zeros_like(d)
    for _ in range(s["permutations"]):
        Yp = Y[rng.permutation(n)]
        exceed += np.abs(cohens_d(X, Yp)) >= np.abs(d) - 1e-12
    p = (exceed + 1) / (s["permutations"] + 1)
    q = np.vstack([bh(row) for row in p])
    return {"d": d, "d_low": lo, "d_high": hi, "top_share": top, "within_topic_d": wd, "p": p, "q": q,
            "groups_used": used}


def word_drivers(F, S, Y, k, axis, sign, n_words):
    """Words behind frame k's lean on an axis: s(w, axis) x (share of w in frame articles - in the
    others), shares averaged over articles. Sums over all words to the bias difference."""
    n = np.asarray(F.sum(axis=1)).ravel()
    P = sp.diags(1.0 / n) @ F
    y = Y[:, k].astype(bool)
    diff = np.asarray(P[y].mean(axis=0)).ravel() - np.asarray(P[~y].mean(axis=0)).ravel()
    contrib = S[:, axis] * diff
    order = np.argsort(-sign * contrib)[:n_words]
    return [(int(w), float(contrib[w])) for w in order if sign * contrib[w] > 0]


def compare_halves(Xc, Yc, Xo, Yo, s, rng):
    """Per frame: correlation of d across the features between Cook and ours, a bootstrap
    interval (both halves resampled), and the overlap of the top_k features by |d|."""
    dc, do = cohens_d(Xc, Yc), cohens_d(Xo, Yo)
    k = min(s["top_k"], Xc.shape[1])
    boots = []
    for _ in range(s["bootstrap"]):
        i, j = rng.integers(0, len(Yc), len(Yc)), rng.integers(0, len(Yo), len(Yo))
        a, b = cohens_d(Xc[i], Yc[i]), cohens_d(Xo[j], Yo[j])
        boots.append([_corr(a[f], b[f]) for f in range(Yc.shape[1])])
    boots = np.array(boots).reshape(-1, Yc.shape[1])
    rows = []
    for f in range(Yc.shape[1]):
        tc, to = set(np.argsort(-np.abs(dc[f]))[:k]), set(np.argsort(-np.abs(do[f]))[:k])
        nc, no = int(Yc[:, f].sum()), int(Yo[:, f].sum())
        lo, hi = (np.nanpercentile(boots[:, f], [2.5, 97.5]) if len(boots) and not np.isnan(boots[:, f]).all()
                  else (np.nan, np.nan))
        rows.append({"cook_articles": nc, "ours_articles": no,
                     "thin": nc < s["compare_min"] or no < s["compare_min"],
                     "d_correlation": _corr(dc[f], do[f]), "corr_low": lo, "corr_high": hi,
                     f"top{k}_overlap": len(tc & to) / k})
    return rows


def _corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------------------ step ----
def settings(cfg):
    f = cfg.get("frames") or {}
    lab = cfg.get("llm_labels") or {}
    s = {"features": str(f.get("features", "bias")), "threshold": str(f.get("threshold", "share")),
         "precision_target": float(f.get("precision_target", 0.7)), "false_alarm": float(f.get("false_alarm", 0.05)),
         "designs": [str(d).upper() for d in f.get("designs", ["A", "B", "C"])],
         "cv_folds": int(f.get("cv_folds", 5)), "inner_folds": int(f.get("inner_folds", 5)),
         "min_articles": int(f.get("min_articles", 5)), "compare_min": int(f.get("compare_min", 15)),
         "random_sets": int(f.get("random_sets", 100)), "eval_bootstrap": int(f.get("eval_bootstrap", 1000)),
         "bootstrap": int(f.get("bootstrap", 500)), "permutations": int(f.get("permutations", 2000)),
         "top_k": int(f.get("top_k", 10)), "check_per_pole": int(f.get("check_per_pole", 7)),
         "words_per_axis": int(f.get("words_per_axis", 10)), "min_group_side": int(f.get("min_group_side", 3)),
         "strongest_axes_for_words": int(f.get("strongest_axes_for_words", 5)),
         "learning_curve": bool(f.get("learning_curve", True)),
         "curve_fractions": [float(x) for x in f.get("curve_fractions", [0.25, 0.5, 0.75, 1.0])],
         "curve_resamples": int(f.get("curve_resamples", 10)),
         "ours_labels": f.get("ours_labels") or "",
         "dataset_file": f.get("dataset_file") or lab.get("dataset_file",
                                                          "resources/framing/chinese_news_framing_dataset.csv"),
         "seed": int(f.get("seed", 42))}
    if s["features"] not in ("bias", "bias_intensity"):
        raise ValueError("frames.features must be bias or bias_intensity")
    if s["threshold"] not in THRESHOLDS:
        raise ValueError(f"frames.threshold must be one of {', '.join(THRESHOLDS)}")
    if not set(s["designs"]) <= set(DESIGNS):
        raise ValueError("frames.designs: A, B and/or C")
    return s


def run_frames(cfg, W=None):
    """Returns the evaluation table. `W` (unit word vectors, rows as the vocabulary) is for
    tests; normally it comes from step 4's cache."""
    t0 = time.time()
    s = settings(cfg)
    rng = np.random.default_rng(s["seed"])
    C = load_cook(cfg, s)
    frames, axes = C["frames"], C["axes"]
    O = load_ours(cfg, s, frames)
    out = cfg.step_dir("frames")
    (out / "models").mkdir(exist_ok=True)
    feat = (lambda D: D["B"]) if s["features"] == "bias" else (lambda D: np.hstack([D["B"], D["I"]]))
    names = [f"bias:{a}" for a in axes["axis_id"]] + \
        ([f"intensity:{a}" for a in axes["axis_id"]] if s["features"] == "bias_intensity" else [])
    Xc, Xo = feat(C), feat(O)
    designs = designs_available(C, O, s)
    log.info("Cook: %d articles (coders' labels; %d test); ours: %d labelled articles (models' labels); "
             "%d frames; %d features (%s); cut-offs: %s; designs %s", len(C["Y"]), (C["split"] == "test").sum(),
             len(O["Y"]), len(frames), Xc.shape[1], s["features"], s["threshold"], ", ".join(designs))

    vocab = (cfg.step_dir("embed") / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    Fc, Fo = cook_counts(cfg, C["docs"], vocab), ours_counts(cfg, O["rows"])
    if W is None:
        from .embed import load_vectors
        W = load_vectors(cfg, vocab)
    W = np.asarray(W, dtype=np.float64)
    gnames = sorted(set(C["groups"]) | set(O["groups"]))
    feature_sets = {"axes": (Xc, Xo), "topic_only": (one_hot(C["groups"], gnames), one_hot(O["groups"], gnames)),
                    "mean_vector": (mean_vectors(W, Fc), mean_vectors(W, Fo))}

    # ---- evaluation: three designs x feature sets
    rows, summary = [], {}
    for d in designs:
        for fs, (A, Bo) in feature_sets.items():
            Y, S, P = run_design(d, A, Bo, C, O, s, s["seed"])
            for k, r in enumerate(evaluate(Y, S, P, rng, s["eval_bootstrap"])):
                rows.append({"design": d, "design_name": DESIGNS[d], "feature_set": fs,
                             "frame": frames[k] if k < len(frames) else "ALL", **r})
            a = rows[-1]
            summary[f"{d}:{fs}"] = {"mean_auc": round(a["auc"], 4), "micro_f1": round(a["f1"], 4)}
            log.info("Design %s %-12s mean AUC %.3f [%.3f, %.3f], micro-F1 %.3f [%.3f, %.3f]", d, fs, a["auc"],
                     a["auc_low"], a["auc_high"], a["f1"], a["f1_low"], a["f1_high"])
    ev = pd.DataFrame(rows)
    ev.round(4).to_csv(out / "evaluation.csv", index=False, encoding="utf-8-sig")

    # ---- random word-pair axes, scored the same way (mean AUC only)
    rnd_rows = []
    t1 = time.time()
    for d in designs:
        Y, S, _ = run_design(d, Xc, Xo, C, O, s, s["seed"], scores_only=True)
        rnd_rows.append({"design": d, "set": "ours", "mean_auc": mean_auc(Y, S)})
    for r in range(s["random_sets"]):
        seed = s["seed"] + 1000 + r
        Rc, Ro = random_pair_bias(W, Fc, C["B"].shape[1], seed), random_pair_bias(W, Fo, C["B"].shape[1], seed)
        if s["features"] == "bias_intensity":   # random axes have no intensity: double the bias set
            Rc2, Ro2 = random_pair_bias(W, Fc, C["B"].shape[1], seed + 500), random_pair_bias(W, Fo, C["B"].shape[1], seed + 500)
            Rc, Ro = np.hstack([Rc, Rc2]), np.hstack([Ro, Ro2])
        for d in designs:
            Y, S, _ = run_design(d, Rc, Ro, C, O, s, s["seed"], scores_only=True)
            rnd_rows.append({"design": d, "set": f"random_{r + 1:03d}", "mean_auc": mean_auc(Y, S)})
        if (r + 1) % 20 == 0:
            log.info("Random axis sets: %d/%d (%.1f min)", r + 1, s["random_sets"], (time.time() - t1) / 60)
    rnd = pd.DataFrame(rnd_rows)
    rnd.round(4).to_csv(out / "random_axes.csv", index=False, encoding="utf-8-sig")
    rnd_summary = {}
    for d in designs:
        g = rnd[rnd["design"] == d]
        ours = float(g[g["set"] == "ours"]["mean_auc"].iloc[0])
        r = g[g["set"] != "ours"]["mean_auc"].values
        rnd_summary[d] = {"ours": round(ours, 4), "random_mean": round(float(r.mean()), 4) if len(r) else None,
                          "ours_above_share": round(float((r < ours).mean()), 3) if len(r) else None}
        if len(r):
            log.info("Design %s: our axes %.3f; random axes %.3f on average; ours above %.0f%% of them",
                     d, ours, r.mean(), 100 * (r < ours).mean())

    # ---- learning curve (design A)
    curve = []
    if s["learning_curve"] and "A" in designs:
        tr = np.flatnonzero(np.isin(C["split"], ["train", "dev"]))
        te = C["split"] == "test"
        for frac in s["curve_fractions"]:
            for r in range(1 if frac >= 1 else s["curve_resamples"]):
                sub = tr if frac >= 1 else rng.choice(tr, max(int(round(frac * len(tr))), 10), replace=False)
                m, cut, _ = fit_full(Xc[sub], C["Y"][sub], s, s["seed"] + r)
                S = m.score(Xc[te])
                curve.append({"share_of_training": frac, "training_articles": len(sub), "resample": r + 1,
                              "mean_auc": mean_auc(C["Y"][te], S), "micro_f1": f1_score(present(S, cut), C["Y"][te])})
        pd.DataFrame(curve).round(4).to_csv(out / "learning_curve.csv", index=False, encoding="utf-8-sig")

    # ---- halves: Cook (coders) against ours (models)
    halves = pd.DataFrame(compare_halves(Xc, C["Y"], Xo, O["Y"], s, rng))
    halves.insert(0, "frame", frames)
    halves.round(4).to_csv(out / "halves.csv", index=False, encoding="utf-8-sig")
    for _, h in halves.iterrows():
        log.info("Halves %-45s r = %5.2f [%5.2f, %5.2f] (Cook %d, ours %d%s)", h["frame"], h["d_correlation"],
                 h["corr_low"], h["corr_high"], h["cook_articles"], h["ours_articles"], ", thin" if h["thin"] else "")

    # ---- final models for step 9: pooled (Cook coders + ours models) and Cook coders only
    Xp, Yp = np.vstack([Xc, Xo]), np.vstack([C["Y"], O["Y"]])
    models = {}
    for kind, X, Y, src in (("pooled", Xp, Yp, "Cook (coders) + ours (models)"),
                            ("cook_coders", Xc, C["Y"], "Cook (coders)")):
        m, cut, S_oof = fit_full(X, Y, s, s["seed"])
        models[kind] = m
        np.savez(out / "models" / f"{kind}.npz", mu=m.mu, sd=m.sd, essence=m.E, precision=m.precision,
                 weights=m.W, ok=m.ok, cutoff=cut, share=Y.mean(0), train_scores=S_oof, train_labels=Y)
        meta = {"labels": src, "articles": int(len(Y)), "frames": frames, "features": names,
                "threshold": s["threshold"], "cutoff": dict(zip(frames, np.round(cut, 6).tolist())),
                "share": dict(zip(frames, Y.mean(0).round(4).tolist())),
                "frames_without_essence": [f for f, o in zip(frames, m.ok) if not o],
                "score": "((x - mu) / sd) . weights[frame]; present when >= cutoff[frame]"}
        (out / "models" / f"{kind}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- describe (Cook, coders' labels, as in step 8) + ours, pooled and the detection weights
    prof, desc = [], {}
    nb = C["B"].shape[1]
    for score, Xs, Xs_o in (("bias", C["B"], O["B"]), ("intensity", C["I"], O["I"])):
        R = describe(Xs, C["Y"], C["groups"], s, rng)
        desc[score] = R
        d_o, d_p = cohens_d(Xs_o, O["Y"]), cohens_d(np.vstack([Xs, Xs_o]), Yp)
        off = 0 if score == "bias" else nb
        has_w = score == "bias" or s["features"] == "bias_intensity"
        for k, f in enumerate(frames):
            for j, a in axes.iterrows():
                prof.append({"frame": f, "score": score, "axis_id": a["axis_id"], "left": a["left"],
                             "right": a["right"], "d": round(float(R["d"][k, j]), 4),
                             "d_low": round(float(R["d_low"][k, j]), 4), "d_high": round(float(R["d_high"][k, j]), 4),
                             "within_topic_d": None if np.isnan(R["within_topic_d"][k, j])
                             else round(float(R["within_topic_d"][k, j]), 4),
                             "groups_used": int(R["groups_used"][k]),
                             f"top{s['top_k']}_share": round(float(R["top_share"][k, j]), 3),
                             "p": round(float(R["p"][k, j]), 5), "q": round(float(R["q"][k, j]), 5),
                             "d_ours": round(float(d_o[k, j]), 4), "d_pooled": round(float(d_p[k, j]), 4),
                             "weight_pooled": round(float(models["pooled"].W[k, off + j]), 5) if has_w else None})
    pdf = pd.DataFrame(prof)
    pdf["abs_d"] = pdf["d"].abs()
    pdf.sort_values(["frame", "score", "abs_d"], ascending=[True, True, False]).drop(columns="abs_d") \
        .to_csv(out / "frame_profiles.csv", index=False, encoding="utf-8-sig")

    # ---- words behind each frame's strongest bias axes, and the hand check (Cook, as in step 8)
    Sw = np.load(cfg.step_dir("score") / "word_scores.npy").astype(np.float64)
    if Sw.shape[0] != len(vocab):
        raise RuntimeError("Step 5's word scores don't match the vocabulary; rerun 'python run.py score'.")
    db = desc["bias"]
    words, check = [], []
    for k, f in enumerate(frames):
        order = np.argsort(-np.abs(db["d"][k]))
        strong = set(order[:s["strongest_axes_for_words"]].tolist())
        pos = [j for j in np.argsort(-db["d"][k]) if db["d"][k, j] > 0][:s["check_per_pole"]]
        neg = [j for j in np.argsort(db["d"][k]) if db["d"][k, j] < 0][:s["check_per_pole"]]
        for j in sorted(strong | set(pos) | set(neg)):
            sign = 1 if db["d"][k, j] > 0 else -1
            ws = word_drivers(Fc, Sw, C["Y"], k, j, sign, s["words_per_axis"])
            text = " ".join(vocab[w] for w, _ in ws)
            if j in strong:
                for rank, (w, c) in enumerate(ws, 1):
                    words.append({"frame": f, "axis_id": axes.at[j, "axis_id"],
                                  "toward": axes.at[j, "right" if sign > 0 else "left"], "rank": rank,
                                  "word": vocab[w], "contribution": round(c, 7)})
            for pole, lst in (("right", pos), ("left", neg)):
                if j in lst:
                    check.append({"frame": f, "toward_pole": axes.at[j, pole], "rank": lst.index(j) + 1,
                                  "axis_id": axes.at[j, "axis_id"], "left": axes.at[j, "left"],
                                  "right": axes.at[j, "right"], "d": round(float(db["d"][k, j]), 3),
                                  "within_topic_d": None if np.isnan(db["within_topic_d"][k, j])
                                  else round(float(db["within_topic_d"][k, j]), 3),
                                  f"top{s['top_k']}_share": round(float(db["top_share"][k, j]), 2),
                                  "q": round(float(db["q"][k, j]), 4), "words": text,
                                  "makes_sense": "", "note": ""})
    pd.DataFrame(words).to_csv(out / "frame_words.csv", index=False, encoding="utf-8-sig")
    chk = pd.DataFrame(check)
    chk["_pole"] = chk["d"] < 0
    chk = chk.sort_values(["frame", "_pole", "rank"]).drop(columns="_pole")
    cfile = out / "profile_check.csv"
    if cfile.exists():
        old = pd.read_csv(cfile, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if "makes_sense" in old.columns and (old["makes_sense"].str.strip() != "").any():
            cfile = out / "profile_check_new.csv"
            log.info("profile_check.csv holds your marks; kept, the new one is profile_check_new.csv")
    chk.to_csv(cfile, index=False, encoding="utf-8-sig")

    info = {"cook_articles": int(len(C["Y"])), "ours_articles": int(len(O["Y"])), "frames": frames,
            "features": s["features"], "settings": s, "designs": {d: DESIGNS[d] for d in designs},
            "evaluation": summary, "random_axes": rnd_summary,
            "halves": halves.set_index("frame")[["d_correlation", "thin"]].round(3).to_dict("index"),
            "significant_axes_q05": {sc: {f: int((desc[sc]["q"][k] < 0.05).sum()) for k, f in enumerate(frames)}
                                     for sc in desc},
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Saved step 8-2 to %s (%.1f min)", out, (time.time() - t0) / 60)
    return ev

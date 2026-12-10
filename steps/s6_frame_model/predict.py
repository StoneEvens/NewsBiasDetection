"""S6 predictions (step 9; Plan F): frame scores, probabilities, marks and explanations for articles
the final model has not learned from.

    python -m steps.s6_frame_model.run predict      (after `frames`; news: `ours`, cook: `cook_coders`)

The model is S6's final model as `frames` saved it, fitted on the training split only (`fit_splits`,
Plan F part 0). For every article S5 has scored in `frames.predict.splits` (default valid and test):

    frame score   = ((x - mu) / sd) . weights[frame]           (the same formula as the model's fit)
    present       = score >= cutoff[frame]                     (the model's cut-offs: share rule on the
                                                                training articles' out-of-fold scores)
    probability   = 1 / (1 + exp(-(a_f * score + b_f)))        (a_f, b_f: a one-dimensional logistic fit
                                                                per frame on the same out-of-fold scores)
    contribution  = z_j * weights[frame, j] per axis j          (sums exactly to the frame score; E6b)

Articles in a split the model learned from get their saved out-of-fold scores instead (score_source
"out_of_fold", no contributions); a split the model learned from is never scored in-sample. Labels are
not needed to score. The valid report compares the valid articles' marks with their labels (news: the
language models' vote; cook: the coders); test labels are never used here (E6a, once, on the frozen
model).

Deliverables (<NBD_DATA>/<dataset>/s6/, a new version on every run, each with its .md sidecar):
    s6_predictions_v<n>.jsonl    article_id, split, score_source, scores, probabilities, pred_frames,
                                 threshold, model_version, profile_version
    s6_contributions_v<n>.jsonl  article_id, frame, score, axes (the `top_axes` largest |contribution|:
                                 feature, axis_id, z, weight, contribution), rest (score minus the listed
                                 axes), for each frame marked present
    s6_contributions_full_v<n>.npz  with contributions: full, every article x frame x feature
Report: output/<dataset>/s6/predict/valid_report.csv (per frame and ALL, as evaluation.csv).

model_version (= profile_version: the profiles come from the same `frames` run) names the model file
and its content: "<kind>-<first 10 hex of its sha256>".
"""
import hashlib
import json

import numpy as np
import pandas as pd

from common.config import log
from steps.s6_frame_model.frames import FRAMES, evaluate, settings

KINDS = {"news": "ours", "cook": "cook_coders"}
_CACHE = {}


def predict_settings(cfg):
    p = (cfg.get("frames") or {}).get("predict") or {}
    out = {"model": str(p.get("model", "ours")), "splits": [str(x) for x in p.get("splits", ["valid", "test"])],
           "contributions": str(p.get("contributions", "top")), "top_axes": int(p.get("top_axes", 20))}
    if out["model"] not in ("ours", "ours_context"):
        raise ValueError("frames.predict.model: ours or ours_context")
    if out["contributions"] not in ("top", "full"):
        raise ValueError("frames.predict.contributions: top or full")
    return out


# ----------------------------------------------------------------------------- model ----
def model_dir(dataset=None):
    from common.paths import data_root
    return data_root(dataset) / "s6" / "models"


def load_model(kind=None, dataset=None):
    """The final model as `frames` saved it, with its version and the probability fit."""
    from common.paths import current_dataset
    dataset = dataset or current_dataset()
    kind = kind or KINDS[dataset]
    path = model_dir(dataset) / f"{kind}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m steps.s6_frame_model.run frames` first")
    z = np.load(path, allow_pickle=False)
    m = {k: z[k] for k in z.files}
    m["meta"] = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    m["kind"], m["dataset"] = kind, dataset
    m["version"] = f"{kind}-{hashlib.sha256(path.read_bytes()).hexdigest()[:10]}"
    if not m["meta"].get("fit_splits") or "article_ids" not in m:
        raise RuntimeError(f"{path} predates Plan F (no fit_splits or article ids): rerun `frames`")
    m["features"] = [tuple(f.split(":", 1)) for f in m["meta"]["features"]]    # (feature, axis_id)
    if kind == "ours_context":           # Plan G: only the held training articles have honest scores
        m["a"], m["b"] = m["cal_a"], m["cal_b"]
        m["oof_ids"], m["oof_scores"] = [str(a) for a in m["held_ids"]], m["held_scores"]
    else:
        m["a"], m["b"] = calibrate(m["train_scores"], m["train_labels"], m["ok"])
        m["oof_ids"], m["oof_scores"] = [str(a) for a in m["article_ids"]], m["train_scores"]
    return m


def calibrate(S, Y, ok):
    """Per frame, a one-dimensional logistic fit of the label on the out-of-fold score (a, b)."""
    from sklearn.linear_model import LogisticRegression
    a, b = np.full(len(ok), np.nan), np.full(len(ok), np.nan)
    for k in range(len(ok)):
        s, y = S[:, k], Y[:, k]
        keep = ~np.isnan(s)
        if ok[k] and 0 < y[keep].sum() < keep.sum():
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(s[keep, None], y[keep])
            a[k], b[k] = lr.coef_[0, 0], lr.intercept_[0]
    return a, b


def features(m, article_ids):
    """The model's features for these articles, in the model's column order (from S5)."""
    from steps.s5_microframe import load_scores
    out = np.zeros((len(article_ids), len(m["features"])))
    for feat in ("bias", "intensity"):
        cols = [j for j, (f, _) in enumerate(m["features"]) if f == feat]
        if cols:
            sc = load_scores(article_ids=article_ids, axis_ids=[m["features"][j][1] for j in cols], feature=feat,
                             dataset=m["dataset"])
            out[:, cols] = sc[feat]
    return out


def standardize(m, X):
    return (np.asarray(X, dtype=np.float64) - m["mu"]) / m["sd"]


def scores(m, Z):
    S = Z @ m["weights"].T
    S[:, ~m["ok"]] = np.nan
    return S


def probabilities(m, S):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1 / (1 + np.exp(-(m["a"][None, :] * S + m["b"][None, :])))


def marks(m, S):
    return np.nan_to_num(S, nan=-np.inf) >= m["cutoff"][None, :]


def score_main(m, ids):
    """ours: (standardized axis scores, frame scores) of these articles."""
    Z = standardize(m, features(m, ids))
    return Z, scores(m, Z), None


def score_context(m, ids, tokens_of):
    """ours_context: (readings, frame scores, details) of these articles; the readings are on the
    standardized axes, so reading . weights = score exactly. details feed top_words()."""
    from steps.s5_microframe import load_words
    from steps.s6_frame_model.context import base_from, kept_tokens, load_params, score_articles, word_scores_for
    vocab, Sw = word_scores_for(m, m["meta"], load_words(dataset=m["dataset"]))
    T = kept_tokens([tokens_of[a] for a in ids], vocab, [str(x) for x in m["modifiers"]])
    base = base_from(m, Sw, "cpu")
    S, R, w, s = score_articles(load_params(m), T, np.arange(len(ids)), base, "cpu", details=True)
    return R, S, {"T": T, "w": w, "s": s, "vocab": vocab, "inv": None}


def top_words(details, i, k, n=10):
    """The n words adding most (in absolute value) to article i's frame k score: weight x the
    word's frame score, summed over the word's occurrences."""
    if details["inv"] is None:
        details["inv"] = {j: t for t, j in details["vocab"].items()}
    T = details["T"]
    lo, hi = T["start"][i], T["start"][i + 1]
    content = T["kind"][lo:hi] == 0
    tid = T["id"][lo:hi][content]
    if not len(tid):
        return []
    c = details["w"][lo:hi][content] * details["s"][lo:hi][content, k]
    uniq, inv = np.unique(tid, return_inverse=True)
    tot = np.bincount(inv, weights=c)
    order = np.argsort(-np.abs(tot))[:n]
    return [{"word": details["inv"][int(uniq[j])], "contribution": _r(tot[j])} for j in order]


def _r(x, n=6):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ------------------------------------------------------------------------------- run ----
def run_predict(cfg):
    from common.io import write_jsonl, write_sidecar
    from common.paths import data_path, latest_version
    from steps.s2_preprocess import load_articles
    from steps.s5_microframe import load_scores

    s, ps = settings(cfg), predict_settings(cfg)
    dataset = cfg.dataset
    kind = ps["model"] if dataset == "news" else KINDS[dataset]
    m = load_model(kind, dataset=dataset)
    fit = set(m["meta"]["fit_splits"])
    split_of, tokens_of = {}, {}
    for r in load_articles(dataset=dataset):          # keep only what is needed (the text is large)
        split_of[r["article_id"]] = r["split"]
        if kind == "ours_context" and r["split"] in ps["splits"]:
            tokens_of[r["article_id"]] = r["tokens"]
    scored = load_scores(axis_ids=[m["features"][0][1]], feature="bias", dataset=dataset)["article_ids"]
    ids = [a for a in scored if split_of.get(a) in ps["splits"]]
    learned_in = set(m["article_ids"]) - set(m["oof_ids"])     # ours_context: its 80%, never scored in-sample
    dropped = sum(a in learned_in for a in ids)
    ids = [a for a in ids if a not in learned_in]
    if not ids:
        raise RuntimeError(f"{dataset}: no scored articles in the splits {ps['splits']}")
    oof_row = {a: i for i, a in enumerate(m["oof_ids"])}
    from_oof = np.array([split_of[a] in fit and a in oof_row for a in ids])
    log.info("%s: %d articles in %s with %s (%s; learned from %s); %d get their %s scores%s",
             dataset, len(ids), "/".join(ps["splits"]), m["kind"], m["version"], "/".join(sorted(fit)),
             int(from_oof.sum()), "held" if kind == "ours_context" else "out-of-fold",
             f"; {dropped} it learned from left out" if dropped else "")

    if kind == "ours_context":
        Z, S, details = score_context(m, ids, tokens_of)
        tokens_of.clear()
    else:
        Z, S, details = score_main(m, ids)
    if from_oof.any():
        S[from_oof] = m["oof_scores"][[oof_row[a] for a, f in zip(ids, from_oof) if f]]
    P, Pr = marks(m, S), probabilities(m, S)

    out_dir = data_path("s6", "x", 1, dataset=dataset).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        v = latest_version("s6", "predictions", dataset=dataset) + 1
    except FileNotFoundError:
        v = 1
    src = "held_training" if kind == "ours_context" else "out_of_fold"
    pred_rows = [{"article_id": a, "split": split_of[a], "score_source": src if f else "held_out",
                  "scores": {fr: _r(S[i, k]) for k, fr in enumerate(FRAMES)},
                  "probabilities": {fr: _r(Pr[i, k], 4) for k, fr in enumerate(FRAMES)},
                  "pred_frames": [fr for k, fr in enumerate(FRAMES) if P[i, k]],
                  "threshold": m["meta"]["threshold"], "model_version": m["version"], "profile_version": m["version"]}
                 for i, (a, f) in enumerate(zip(ids, from_oof))]
    pred_path = data_path("s6", "predictions", v, dataset=dataset)
    write_jsonl(pred_path, pred_rows)

    con_rows, held = [], np.flatnonzero(~from_oof)
    W, feats = m["weights"], m["features"]
    for i in held:
        for k in np.flatnonzero(P[i]):
            c = Z[i] * W[k]
            top = np.argsort(-np.abs(c))[:ps["top_axes"]]
            con_rows.append({"article_id": ids[i], "frame": FRAMES[k], "score": _r(S[i, k]),
                             "axes": [{"feature": feats[j][0], "axis_id": feats[j][1], "z": _r(Z[i, j], 4),
                                       "weight": _r(W[k, j]), "contribution": _r(c[j])} for j in top],
                             "rest": _r(S[i, k] - c[top].sum()), "model_version": m["version"],
                             **({"words": top_words(details, i, k)} if details is not None else {})})
    con_path = data_path("s6", "contributions", v, dataset=dataset)
    write_jsonl(con_path, con_rows)
    if ps["contributions"] == "full":
        np.savez_compressed(data_path("s6", "contributions_full", v, "npz", dataset=dataset),
                            article_ids=np.array([ids[i] for i in held], dtype=str), frames=np.array(FRAMES),
                            features=np.array([f"{f}:{a}" for f, a in feats]),
                            contributions=(Z[held, None, :] * W[None, :, :]).astype(np.float32))

    report = _valid_report(cfg, s, m, ids, S, P, split_of)
    if kind != "ours" and report is not None:
        _compare_valid(cfg, s, m, ids, S, P, report)
    n_split = pd.Series([split_of[a] for a in ids]).value_counts().to_dict()
    params = {"dataset": dataset, "model": m["kind"], "model_version": m["version"],
              "model_fit_splits": sorted(fit), "model_articles": m["meta"]["articles"],
              "essence": m["meta"]["essence"], "threshold": m["meta"]["threshold"], "splits": ps["splits"],
              "articles_per_split": n_split, "top_axes": ps["top_axes"], "contributions": ps["contributions"]}
    checks = [f"{len(ids)} articles, each with all {len(FRAMES)} frames' scores and probabilities",
              f"{int(from_oof.sum())} articles in a split the model learned from: "
              f"{'held' if kind == 'ours_context' else 'out-of-fold'} scores, no contributions"
              + (f"; {dropped} articles it learned from left out" if dropped else ""),
              "contributions: the listed axes plus rest equal the score (tests/test_predict.py)",
              "test labels not used"]
    if report is not None:
        allr = report.iloc[-1]
        checks.append(f"valid: mean AUC {allr['auc']:.4f}, micro-F1 {allr['f1']:.4f} ({int(allr['articles'])} articles)")
    write_sidecar(pred_path, params=params, n_rows=len(pred_rows), checks=checks,
                  notes="Scores and marks of S6's final model for articles it did not learn from (Plan F).")
    write_sidecar(con_path, params=params, n_rows=len(con_rows), checks=checks[2:3],
                  notes="Per article and frame marked present: the axes contributing most to the frame score.")
    log.info("Saved %s (%d articles) and %s (%d rows)", pred_path.name, len(pred_rows), con_path.name, len(con_rows))
    return pred_rows


def valid_labels(dataset, ids, split_of):
    """The labels of the valid articles among ids (news: the language models' vote, frames_all;
    cook: the coders' final labels), as S6 reads them; (valid ids with a label, label matrix)."""
    if dataset == "cook":
        from steps.s4_frames import load_gold
        lab = {r["article_id"]: r["final_frames"] for r in load_gold(dataset=dataset)}
    else:
        from steps.s4_frames import load_frames_llm
        lab = {r["article_id"]: r["frames_all"] for r in load_frames_llm(dataset=dataset)}
    vid = [a for a in ids if split_of.get(a) == "valid" and a in lab]
    return vid, np.array([[f in lab[a] for f in FRAMES] for a in vid], dtype=int).reshape(len(vid), len(FRAMES))


def _valid_report(cfg, s, m, ids, S, P, split_of):
    """Valid articles only: their marks against their labels (evaluation.csv's columns)."""
    pos = {a: i for i, a in enumerate(ids)}
    vid, Y = valid_labels(cfg.dataset, ids, split_of)
    if not vid:
        log.info("No labelled valid articles among the predictions: no valid report")
        return None
    keep = vid
    rows_i = [pos[a] for a in vid]
    ev = pd.DataFrame(evaluate(Y, S[rows_i], P[rows_i], np.random.default_rng(s["seed"]), s["eval_bootstrap"]))
    ev.insert(0, "frame", FRAMES + ["ALL"])
    ev.insert(1, "model_version", m["version"])
    out = cfg.step_dir("frames") / "predict"
    out.mkdir(exist_ok=True)
    name = "valid_report.csv" if m["kind"] == "ours" else f"valid_report_{m['kind']}.csv"
    ev.round(4).to_csv(out / name, index=False, encoding="utf-8-sig")
    allr = ev.iloc[-1]
    log.info("Valid (%d articles, %s): mean AUC %.4f, micro-F1 %.4f", len(keep), m["kind"], allr["auc"], allr["f1"])
    ev.attrs["valid_ids"], ev.attrs["Y"], ev.attrs["rows"] = vid, Y, rows_i
    return ev


def _compare_valid(cfg, s, m, ids, S, P, report, n_boot=1000):
    """Plan G's check: this model against ours on the same valid articles, paired bootstrap
    (mean AUC, micro-F1) and per frame; predict/valid_compare.csv."""
    from steps.s6_frame_model.frames import f1_score, mean_auc
    vid, Y, rows = report.attrs["valid_ids"], report.attrs["Y"], report.attrs["rows"]
    m0 = load_model("ours", dataset=m["dataset"])
    _, S0, _ = score_main(m0, vid)
    P0 = marks(m0, S0)
    S1, P1 = S[rows], P[rows]
    rng = np.random.default_rng(s["seed"])
    da0, df0 = mean_auc(Y, S1) - mean_auc(Y, S0), f1_score(P1, Y) - f1_score(P0, Y)
    da, dfs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(Y), len(Y))
        da.append(mean_auc(Y[i], S1[i]) - mean_auc(Y[i], S0[i]))
        dfs.append(f1_score(P1[i], Y[i]) - f1_score(P0[i], Y[i]))
    rows_out = [{"frame": "ALL", "articles": len(Y), "auc_ours": mean_auc(Y, S0), f"auc_{m['kind']}": mean_auc(Y, S1),
                 "d_auc": da0, "d_auc_low": np.nanpercentile(da, 2.5), "d_auc_high": np.nanpercentile(da, 97.5),
                 "f1_ours": f1_score(P0, Y), f"f1_{m['kind']}": f1_score(P1, Y), "d_f1": df0,
                 "d_f1_low": np.nanpercentile(dfs, 2.5), "d_f1_high": np.nanpercentile(dfs, 97.5)}]
    for k, fr in enumerate(FRAMES):
        f0, f1 = f1_score(P0[:, k:k + 1], Y[:, k:k + 1]), f1_score(P1[:, k:k + 1], Y[:, k:k + 1])
        rows_out.append({"frame": fr, "articles": len(Y), "with_frame": int(Y[:, k].sum()),
                         "f1_ours": f0, f"f1_{m['kind']}": f1, "d_f1": f1 - f0})
    out = cfg.step_dir("frames") / "predict"
    pd.DataFrame(rows_out).round(4).to_csv(out / "valid_compare.csv", index=False, encoding="utf-8-sig")
    log.info("Valid, %s against ours (%d articles): AUC %+.4f [%+.4f, %+.4f], F1 %+.4f [%+.4f, %+.4f]", m["kind"],
             len(Y), da0, rows_out[0]["d_auc_low"], rows_out[0]["d_auc_high"], df0, rows_out[0]["d_f1_low"],
             rows_out[0]["d_f1_high"])
    return rows_out


# --------------------------------------------------------------------- public interface ----
def load_predictions(model_version=None, dataset=None, version=None):
    from common.io import read_jsonl
    from common.paths import data_path, latest_version
    v = version or latest_version("s6", "predictions", dataset=dataset)
    rows = read_jsonl(data_path("s6", "predictions", v, dataset=dataset))
    return [r for r in rows if model_version is None or r["model_version"] == model_version]


def predict(microframe=None, dataset=None, tokens=None, model=None):
    """One article. model ours (default; news) or cook_coders (cook): microframe = {"bias":
    {axis_id: value}, "intensity": {...}} (intensity only for a bias_intensity model; a flat
    {axis_id: value} is read as bias). model ours_context (Plan G): tokens = the article's S2
    tokens instead (the reading needs its words). Returns scores, probabilities, pred_frames,
    contribution ({frame: {"<feature>:<axis_id>": value}}, every frame with an essence; each frame's
    contributions sum to its score) and model_version."""
    from common.paths import current_dataset
    dataset = dataset or current_dataset()
    kind = model or KINDS[dataset]
    path = model_dir(dataset) / f"{kind}.npz"
    key = (dataset, kind, path.stat().st_mtime_ns if path.exists() else None)   # a rerun of frames reloads
    if key not in _CACHE:
        _CACHE[key] = load_model(kind, dataset=dataset)
    m = _CACHE[key]
    if kind == "ours_context":
        if tokens is None:
            raise ValueError("ours_context reads the article's words: pass tokens (S2's token list)")
        z, S, _ = score_context(m, ["_"], {"_": list(tokens)})
    else:
        mf = microframe if ("bias" in microframe and isinstance(microframe["bias"], dict)) else {"bias": microframe}
        missing = [f"{f}:{a}" for f, a in m["features"] if a not in mf.get(f, {})]
        if missing:
            raise KeyError(f"microframe lacks {len(missing)} of the model's features, e.g. {missing[:3]}")
        z = standardize(m, [[mf[f][a] for f, a in m["features"]]])
        S = scores(m, z)
    P, Pr = marks(m, S), probabilities(m, S)
    names = [f"{f}:{a}" for f, a in m["features"]]
    return {"scores": {fr: _r(S[0, k]) for k, fr in enumerate(FRAMES)},
            "probabilities": {fr: _r(Pr[0, k], 4) for k, fr in enumerate(FRAMES)},
            "pred_frames": [fr for k, fr in enumerate(FRAMES) if P[0, k]],
            "contribution": {fr: dict(zip(names, (z[0] * m["weights"][k]).tolist()))
                             for k, fr in enumerate(FRAMES) if m["ok"][k]},
            "model_version": m["version"]}


__all__ = ["run_predict", "load_predictions", "predict", "load_model"]

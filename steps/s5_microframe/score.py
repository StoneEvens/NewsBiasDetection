"""S5 (score) (python run.py score): bias and intensity of every article on every axis.

FrameAxis microframe scores (Kwak et al. 2021). For article d, axis a, and the article's
vocabulary words w with counts f(w):

    s(w, a)         = cos(vector(w), axis vector a)                  word score, -1 .. +1
    bias(d, a)      = sum_w f(w) s(w, a) / sum_w f(w)                 weighted mean word score
    mu(a)           = mean over all articles of bias(d, a)            corpus baseline
    intensity(d, a) = sum_w f(w) (s(w, a) - mu(a))^2 / sum_w f(w)     spread around the baseline

Positive bias = the article's words lean toward the axis's right pole. The baseline mu counts
every article once, as in the old program. Computed for all articles at once with sparse
matrix products; no GPU (S5 (embed)'s cached vectors are used).

Output (output/<dataset>/s5/score/):
    bias.npy, intensity.npy   article x axis scores; rows follow docs.csv, columns axes.csv
    docs.csv, axes.csv        row and column labels (copied from S5 (embed))
    corpus_mean.npy           mu for every axis
    word_scores.npy           s(w, a), vocabulary word x axis (rows follow
                              s5/embed/vocabulary.txt); the cook dataset is scored with news's (Plan D)
    axis_summary.csv          per axis: mean, spread, lowest and highest bias and intensity
    info.json                 model, axis file and checksum, vocabulary size, article count
"""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

from common.config import log
from .embed import load_vectors
from .vocab import load_vocabulary

AXIS_CHUNK = 64


def word_axis_scores(W, A):
    """s(w, a) for unit word vectors W (words x dims) and unit axis vectors A (axes x dims).
    Computed in float64 (協作規範 S5–S7: 數值計算用 float64; D-023); stored as float32 by run_score."""
    return np.asarray(W, dtype=np.float64) @ np.asarray(A, dtype=np.float64).T


def bias_intensity(F, S, mu=None):
    """(bias, intensity, mu) for count matrix F (articles x words) and word scores S. mu is the
    baseline per axis; None = the mean bias of these articles (S5 (score)). The cook dataset passes news's
    mu so other articles are scored on the same scale."""
    n = np.asarray(F.sum(axis=1)).ravel().astype(np.float64)
    if (n == 0).any():
        raise ValueError("an article has no vocabulary words")
    B = np.empty((F.shape[0], S.shape[1]), dtype=np.float32)
    I = np.empty_like(B)
    fixed = mu is not None
    mu = np.asarray(mu, dtype=np.float64).copy() if fixed else np.empty(S.shape[1], dtype=np.float64)
    for j in range(0, S.shape[1], AXIS_CHUNK):
        Sc = S[:, j:j + AXIS_CHUNK].astype(np.float64)
        b = np.asarray(F @ Sc) / n[:, None]
        q = np.asarray(F @ (Sc * Sc)) / n[:, None]
        m = mu[j:j + AXIS_CHUNK] if fixed else b.mean(axis=0)
        B[:, j:j + AXIS_CHUNK] = b
        # = sum f (s - m)^2 / n; rounding can leave -1e-12 where the true value is 0
        I[:, j:j + AXIS_CHUNK] = np.maximum(q - 2.0 * m * b + m * m, 0.0)
        if not fixed:
            mu[j:j + AXIS_CHUNK] = m
    return B, I, mu


def run_score(cfg):
    src = cfg.step_dir("embed")
    if not (src / "axis_vectors.npy").exists():
        raise RuntimeError("No axis vectors yet. Run 'python run.py embed' first.")
    vocab, F, docs = load_vocabulary(cfg)
    A = np.load(src / "axis_vectors.npy")
    axes = pd.read_csv(src / "axes.csv", dtype=str, encoding="utf-8-sig").fillna("")
    if len(axes) != A.shape[0]:
        raise RuntimeError("axes.csv and axis_vectors.npy disagree; rerun 'python run.py embed'")
    log.info("Scoring %d articles x %d axes (vocabulary %d words)", F.shape[0], len(axes), len(vocab))

    if cfg.dataset == "news":
        S = word_axis_scores(load_vectors(cfg, vocab), A)
        B, I, mu = bias_intensity(F, S)
    else:                                         # cook: news's word scores and corpus mean (Plan D)
        base = cfg.step_dir("score", dataset="news")
        S = np.load(base / "word_scores.npy").astype(np.float64)
        mu = np.load(base / "corpus_mean.npy")
        if S.shape != (len(vocab), len(axes)):
            raise RuntimeError("news's word_scores.npy does not match the vocabulary and axes; rerun news's S5")
        B, I, _ = bias_intensity(F, S, mu=mu)
    for name, M in (("bias", B), ("intensity", I)):
        if not np.isfinite(M).all():
            raise RuntimeError(f"{name} has missing or infinite values")

    out = cfg.step_dir("score")
    np.save(out / "bias.npy", B)
    np.save(out / "intensity.npy", I)
    np.save(out / "corpus_mean.npy", mu)
    np.save(out / "word_scores.npy", S.astype(np.float32))   # storage precision float32 (D-023)
    shutil.copyfile(src / "docs.csv", out / "docs.csv")
    shutil.copyfile(src / "axes.csv", out / "axes.csv")

    summary = pd.DataFrame({
        "axis_id": axes["axis_id"], "left": axes["left"], "right": axes["right"],
        "bias_mean": B.mean(0), "bias_sd": B.std(0, ddof=1), "bias_min": B.min(0), "bias_max": B.max(0),
        "intensity_mean": I.mean(0), "intensity_sd": I.std(0, ddof=1),
        "intensity_min": I.min(0), "intensity_max": I.max(0)})
    summary.round(5).to_csv(out / "axis_summary.csv", index=False, encoding="utf-8-sig")

    axis_file = cfg.path((cfg.get("axes") or {}).get("file", "steps/s5_microframe/resources/axes/axes_zh.csv"))
    e = cfg.get("embedding") or {}
    info = {"embedding_model": e.get("model"), "embedding_dtype": e.get("dtype"),
            "embedding_backend": e.get("backend"), "axis_file": axis_file.relative_to(cfg.base_dir).as_posix()
            if axis_file.is_relative_to(cfg.base_dir) else str(axis_file),
            "axis_file_md5": hashlib.md5(axis_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if axis_file.exists() else None,   # line endings as LF: same on Windows and Linux
            "articles": int(F.shape[0]), "axes": int(len(axes)), "vocabulary": int(len(vocab)),
            "dataset": cfg.dataset, "scale": "own corpus mean" if cfg.dataset == "news"
            else "news's vocabulary, word scores and corpus mean"}
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("Bias: median spread across articles %.4f; intensity: median %.4f", float(np.median(B.std(0))),
             float(np.median(I.mean(0))))
    log.info("Saved scores to %s", out)
    return B, I, mu

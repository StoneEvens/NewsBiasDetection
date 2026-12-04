"""Fit S4's per-frame cut-offs on Cook et al.'s coded articles (a tool, not a pipeline step; Plan D).

    python tools/cutoffs/fit_cutoffs.py [--config config.yaml] [--answers <labels.csv>] [--method share|f1]

S4 combines the two voting models (cap.models, D-024) by adding their strengths (0-3 per frame) and
marks a frame present when the total reaches the frame's cut-off. The cut-offs change only when the
models or the codebook change, so this tool fits them once and S4 only reads the file:

    share (default)  per frame, the total whose share of articles marked is closest to the coders'
                     share on Cook's train + dev articles (PCut); ties go to the lower total
    f1               the total that maximizes the frame's F1 against the coders on train + dev

Input:
    --answers   the models' strengths on Cook's articles: a CSV with doc_id (the article's link),
                model, think, note and one column per frame, as S4 writes it for the cook dataset
                (default <output>/cook/s4/llm_labels/labels.csv)
    the coders' final labels and Cook's official split, from llm_labels.dataset_file
Output:
    steps/s4_frames/resources/cutoffs/cutoffs_<key1>_<key2>.csv   (committed; S4 reads it,
        llm_labels.cutoffs_file) with frame, total_at, mean_at, coders_share, marked_share,
        f1_fitted, f1_test, fitted_on, models, method
    data/cutoffs/report_<key1>_<key2>.md                            a short report
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import load_config, log, setup_logging  # noqa: E402


def f1(P, Y):
    """Micro-F1 between two 0/1 matrices (symmetric)."""
    P, Y = np.asarray(P).astype(bool), np.asarray(Y).astype(bool)
    tot = P.sum() + Y.sum()
    return 2 * (P & Y).sum() / tot if tot else np.nan


def fit_share_cutoffs(total, Y, n_models):
    """Matching frame share (PCut): per frame, the total (1 .. 3 x models) whose share of articles
    marked is closest to the coders' share; ties go to the lower total."""
    grid = range(1, 3 * n_models + 1)
    return np.array([min(grid, key=lambda t: abs((total[:, k] >= t).mean() - Y[:, k].mean()))
                     for k in range(Y.shape[1])], dtype=int)


def fit_f1_cutoffs(total, Y, n_models):
    """Per-frame total maximizing F1 on Cook train + dev. Ties choose the lower total; 3 x models + 1
    is allowed, so a frame can be marked absent everywhere when that fits best."""
    grid = range(1, 3 * n_models + 2)
    return np.array([min(grid, key=lambda t: -f1((total[:, k] >= t).astype(int), Y[:, k]))
                     for k in range(Y.shape[1])], dtype=int)


def default_file(cfg) -> Path:
    """The cut-off file for the config's two voting models (cap.models keys)."""
    from common.models import config_keys
    keys = config_keys(cfg.get("cap") or {}, "cap")
    return cfg.path(f"steps/s4_frames/resources/cutoffs/cutoffs_{keys[0]}_{keys[1]}.csv")


def fit(answers: pd.DataFrame, sources: list[str], codes: list[str], final: pd.Series, split: pd.Series,
        method: str = "share") -> pd.DataFrame:
    """answers: one row per article and model (doc_id, source, frame columns); sources: the voting
    models as model|think_on/off[|note], in vote order; final: doc_id -> list of the coders' frames;
    split: doc_id -> train | dev | test."""
    ids = sorted(set(answers["doc_id"]) & set(final.index))
    mats = []
    for src in sources:
        a = answers[answers["source"] == src].drop_duplicates("doc_id", keep="last").set_index("doc_id")
        missing = [d for d in ids if d not in a.index]
        if len(missing) == len(ids):
            raise ValueError(f"no answers from {src}")
        mats.append(a.reindex(ids)[codes].to_numpy(dtype=float))
    A = np.stack(mats)
    answered = ~np.isnan(A).any(axis=(0, 2))
    Y = np.array([[c in final[d] for c in codes] for d in ids], dtype=int)
    sp = split.reindex(ids).fillna("").astype(str).to_numpy()
    fit_on = np.isin(sp, ["train", "dev"]) & answered
    if not fit_on.any():
        raise ValueError("no answered train or dev article to fit on")
    test = (sp == "test") & answered
    total = np.nan_to_num(A).sum(0)
    n = len(sources)
    cut = fit_f1_cutoffs(total[fit_on], Y[fit_on], n) if method == "f1" else fit_share_cutoffs(total[fit_on], Y[fit_on], n)
    return pd.DataFrame({
        "frame": codes, "total_at": cut, "mean_at": np.round(cut / n, 3),
        "coders_share": Y[fit_on].mean(0).round(3), "marked_share": (total[fit_on] >= cut).mean(0).round(3),
        "f1_fitted": [round(f1((total[fit_on, k] >= cut[k]).astype(int), Y[fit_on, k]), 3) for k in range(len(codes))],
        "f1_test": [round(f1((total[test, k] >= cut[k]).astype(int), Y[test, k]), 3) if test.any() else np.nan
                    for k in range(len(codes))],
        "fitted_on": int(fit_on.sum()), "models": " + ".join(sources), "method": method})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--answers", type=Path, default=None, help="the models' strengths on Cook's articles (CSV)")
    p.add_argument("--method", choices=["share", "f1"], default=None, help="default: llm_labels.cutoff")
    p.add_argument("--out", type=Path, default=None, help="default: the file for the config's two models")
    a = p.parse_args(argv)
    setup_logging()
    from steps.s4_frames import load_definitions, settings, source_name
    cfg = load_config(a.config, dataset="cook")
    s = settings(cfg)
    method = a.method or s["cutoff"]
    if method not in ("share", "f1"):
        raise SystemExit(f"llm_labels.cutoff is {method!r}: only share and f1 cut-offs are fitted")
    codes = list(load_definitions(cfg.path(s["definitions_file"]))["frame"])
    sources = [m["source"] for m in s["models"] if m["vote"]]
    answers_file = a.answers or cfg.step_dir("llm_labels") / "labels.csv"
    ans = pd.read_csv(answers_file, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    notes = ans["note"] if "note" in ans else pd.Series([""] * len(ans))
    ans["source"] = [source_name(m, str(t).lower() == "true", "" if pd.isna(n) else str(n))
                     for m, t, n in zip(ans["model"], ans["think"], notes)]
    ds = pd.read_csv(cfg.path(s["dataset_file"]), dtype=str, keep_default_na=False).drop_duplicates("web_link")
    ds = ds.set_index("web_link")
    final = ds["frames"].map(lambda v: [f.strip() for f in v.split(",") if f.strip()])
    table = fit(ans, sources, codes, final, ds["dataset_splits"], method)
    out = a.out or default_file(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8-sig")
    rep = cfg.tool_dir("cutoffs") / f"report_{out.stem.replace('cutoffs_', '')}.md"
    rep.write_text(
        f"# {out.name}\n\n- 產生時間：{datetime.now():%Y-%m-%d %H:%M}\n- 答案：{answers_file}\n"
        f"- 模型：{' + '.join(sources)}\n- 方法：{method}；擬合篇數（train + dev）：{table['fitted_on'].iat[0]}\n\n"
        + table.to_csv(index=False) + "\n", encoding="utf-8")
    log.info("Cut-offs (%s, fitted on %d Cook articles) written to %s: %s", method, table["fitted_on"].iat[0], out,
             ", ".join(f"{c} {t}" for c, t in zip(table["frame"], table["total_at"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())

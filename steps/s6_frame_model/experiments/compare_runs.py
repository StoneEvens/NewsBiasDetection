"""Compare arms across experiment runs on the same splits (Plan E): paired bootstrap per seed,
overall (mean AUC, micro-F1) and per frame (F1).

    python -m steps.s6_frame_model.experiments.compare_runs --config config.prototype.yaml \\
        --against word_weights_context:wordw_mod \\
        --runs negation_axes_ok:wordw_mod negation_axes_all:wordw_mod negation_axes_ok_raw:wordw_mod \\
        --out negation_axes_compare

Each run:arm reads experiments/<run>/scores.npz (keys <arm>__<seed>__S / __P, and Y). Writes
experiments/<out>/paired.csv and per_frame.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(exp, spec):
    run, arm = spec.split(":", 1)
    z = np.load(exp / run / "scores.npz", allow_pickle=False)
    seeds = sorted({int(k.split("__")[1]) for k in z.files if k.startswith(arm + "__") and k.endswith("__S")})
    if not seeds:
        raise KeyError(f"{run} has no arm {arm}")
    return z["Y"], {sd: (z[f"{arm}__{sd}__S"], z[f"{arm}__{sd}__P"].astype(bool)) for sd in seeds}


def compare(exp, against, runs, n_boot=200, seed=42):
    from steps.s6_frame_model.experiments.learned_attention import paired
    from steps.s6_frame_model.frames import FRAMES, f1_score
    Y, base = load(exp, against)
    rows, frames = [], []
    for spec in [against] + list(runs):
        Ya, got = load(exp, spec)
        if Ya.shape != Y.shape or not (Ya == Y).all():
            raise RuntimeError(f"{spec}: other articles or order than {against}")
        for sd, (S, P) in got.items():
            if spec != against and sd in base:
                Sb, Pb = base[sd]
                rows.append({"run": spec, "against": against, "seed": sd,
                             **paired(Y, S, P, Sb, Pb, np.random.default_rng(seed), n_boot)})
            for k, f in enumerate(FRAMES):
                frames.append({"run": spec, "seed": sd, "frame": f, "f1": f1_score(P[:, k:k + 1], Y[:, k:k + 1])})
    pf = pd.DataFrame(frames).groupby(["frame", "run"])["f1"].mean().unstack()
    pf = pf[[against] + [r for r in runs]]
    for r in runs:
        pf[f"diff {r}"] = pf[r] - pf[against]
    return pd.DataFrame(rows), pf


def main(argv=None):
    from common.config import load_config, log, setup_logging
    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(root / "config.yaml"))
    p.add_argument("--against", required=True, help="run:arm every other is compared with")
    p.add_argument("--runs", nargs="+", required=True, help="run:arm ...")
    p.add_argument("--out", default="compare")
    p.add_argument("--bootstrap", type=int, default=200)
    a = p.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config, dataset="news")
    exp = cfg.step_dir("frames", dataset="news") / "experiments"
    pr, pf = compare(exp, a.against, a.runs, a.bootstrap)
    out = exp / a.out
    out.mkdir(exist_ok=True)
    pr.round(4).to_csv(out / "paired.csv", index=False, encoding="utf-8-sig")
    pf.round(4).to_csv(out / "per_frame.csv", encoding="utf-8-sig")
    for _, r in pr.iterrows():
        log.info("%-34s seed %d vs %s: AUC %+.4f [%+.4f, %+.4f], F1 %+.4f [%+.4f, %+.4f]", r["run"], r["seed"],
                 r["against"], r["d_auc"], r["d_auc_low"], r["d_auc_high"], r["d_f1"], r["d_f1_low"], r["d_f1_high"])
    log.info("Per frame F1 (mean over seeds):\n%s", pf.round(3).sort_values(a.against).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

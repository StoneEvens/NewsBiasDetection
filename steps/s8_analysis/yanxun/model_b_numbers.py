"""報告第 5.2 節方案 B 的數字（彥勳，2026-12-21）：框架全部改用我們模型（S6）的預測。

先跑 lean_analysis（--max-frames 0，每篇不限框架數）：

    python -m steps.s8_analysis.yanxun.lean_analysis --scope heldout --max-frames 0 --periods all,2026 --out output/s8/yanxun/model_b
    python -m steps.s8_analysis.yanxun.lean_analysis --scope full    --max-frames 0 --periods all,2026 --out output/s8/yanxun/model_b_full

再跑這支，從兩個輸出資料夾整理數字，另外算 PCA 與 Quality_of_life 裡的無政策議題比例：

    python -m steps.s8_analysis.yanxun.model_b_numbers

框架：S6 的判斷（heldout：s6_predictions 的 valid + test；full：ours 的 train out-of-fold 加 valid + test）。
主題：S3 兩個模型一致的 CAP 議題（cap_code 非空），不一致的文章主題為空，不進主題相關的量。
輸出 output/s8/yanxun/model_b_numbers.json 與 .md。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from steps.s8_analysis.yanxun import s6_source
from steps.s8_analysis.yanxun.lean_analysis import NO_POLICY

BLUE, MIDDLE, GREEN = ["ctinews", "tvbs"], ["ettoday", "cna", "pts"], ["ltn", "setn"]
PUBLIC = ["cna", "pts"]
COMMERCIAL = ["ctinews", "tvbs", "ettoday", "ltn", "setn"]
MEASURES = ["frames_raw", "frames_topic_adj_actual", "frames_topic_mix", "frames_beyond_topic", "topics",
            "topics_policy_only", "axes_raw", "axes_within_topic"]


def pca(V: pd.DataFrame):
    """7 家媒體 x 14 框架；每欄減平均（不標準化，單位是百分點），SVD。另給標準化（每欄除標準差）的版本。"""
    out = {}
    for name, X in (("centered", V - V.mean()), ("standardized", (V - V.mean()) / V.std(ddof=0))):
        U, s, Vt = np.linalg.svd(X.to_numpy(float), full_matrices=False)
        ev = s ** 2 / (s ** 2).sum()
        load = pd.Series(Vt[0], index=V.columns)
        sign = 1 if load.abs().idxmax() and load[load.abs().idxmax()] > 0 else -1
        out[name] = {"pc1": round(float(ev[0]), 4), "pc2": round(float(ev[1]), 4), "pc1_pc2": round(float(ev[:2].sum()), 4),
                     "pc1_scores": {o: round(float(v), 2) for o, v in zip(V.index, sign * U[:, 0] * s[0])},
                     "pc2_scores": {o: round(float(v), 2) for o, v in zip(V.index, U[:, 1] * s[1])},
                     "pc1_loadings": {k: round(float(v), 3) for k, v in (sign * load).sort_values().items()}}
    return out


def qol_no_policy(F, period):
    m = F.meta
    sel = np.ones(len(m), bool) if period == "all" else m["month"].astype(str).str.startswith(period).to_numpy()
    q = F.P[:, s6_source.FRAMES.index("Quality_of_life")] == 1
    d = m.loc[sel & q, ["outlet", "topic"]].copy()
    d["no_policy"] = d["topic"] == NO_POLICY
    d["agreed"] = d["topic"].notna()
    res = {}
    for g, outs in (("commercial", COMMERCIAL), ("cna_pts", PUBLIC)):
        x = d[d["outlet"].isin(outs)]
        xa = x[x["agreed"]]
        per = xa.groupby("outlet")["no_policy"].mean()
        res[g] = {"qol_articles": int(len(x)), "qol_articles_topic_agreed": int(len(xa)),
                  "no_policy_pct_of_agreed_pooled": round(100 * xa["no_policy"].mean(), 1),
                  "no_policy_pct_of_agreed_outlet_mean": round(100 * per.mean(), 1),
                  "no_policy_pct_of_all_qol_pooled": round(100 * x["no_policy"].mean(), 1),
                  "by_outlet_pct_of_agreed": {o: round(100 * v, 1) for o, v in per.items()}}
    # 對照：全部文章（不限 Quality_of_life）中無政策議題的比例
    a = m.loc[sel & m["topic"].notna().to_numpy(), ["outlet", "topic"]]
    for g, outs in (("commercial", COMMERCIAL), ("cna_pts", PUBLIC)):
        res[g]["no_policy_pct_all_articles_pooled"] = round(100 * (a.loc[a["outlet"].isin(outs), "topic"] == NO_POLICY).mean(), 1)
    return res


def summarize(out_dir: Path, F):
    R = {"frames_source": F.source, "periods": {}}
    for period in ("all", "2026"):
        p = out_dir / period
        dec = pd.read_csv(p / "decomposition.csv", encoding="utf-8-sig").set_index("measure")
        fr = pd.read_csv(p / "outlet_values_frames_raw.csv", index_col=0, encoding="utf-8-sig")
        feat = pd.read_csv(p / "features_frames_raw.csv", encoding="utf-8-sig").set_index("feature")
        bey = pd.read_csv(p / "features_frames_beyond_topic.csv", encoding="utf-8-sig").set_index("feature")
        top = feat["blue_minus_green"].abs().sort_values(ascending=False)
        topb = bey["blue_minus_green"].abs().sort_values(ascending=False)
        n = {}
        meta = F.meta if period == "all" else F.meta[F.meta["month"].astype(str).str.startswith(period)]
        n = meta["outlet"].value_counts().to_dict()
        R["periods"][period] = {
            "articles": int(len(meta)), "articles_by_outlet": {k: int(v) for k, v in n.items()},
            "frames_pct": fr.round(1).to_dict(orient="index"),
            "decomposition": {k: {c: dec.loc[k, c] for c in ("lean_share", "rank_among_232", "p_perm", "boot_ci95",
                                                             "public_wire_vs_commercial_share", "public_wire_vs_commercial_p",
                                                             "best_2split", "best_2split_share", "best_232", "best_232_share")}
                              for k in MEASURES if k in dec.index},
            "blue_minus_green_frames_raw_top3": {k: round(float(feat.loc[k, "blue_minus_green"]), 2) for k in top.index[:3]},
            "blue_minus_green_beyond_topic_top3": {k: round(float(bey.loc[k, "blue_minus_green"]), 2) for k in topb.index[:3]},
            "ltn_minus_setn_public_opinion": round(float(fr.loc["ltn", "Public_opinion"] - fr.loc["setn", "Public_opinion"]), 2),
            "ltn_setn_public_opinion": [round(float(fr.loc["ltn", "Public_opinion"]), 1), round(float(fr.loc["setn", "Public_opinion"]), 1)],
            "largest_within_group_pair_frames_raw": feat.sort_values("largest_within_group_gap", ascending=False)
                [["largest_within_group_pair", "largest_within_group_gap"]].head(3).round(2).reset_index().to_dict(orient="records"),
            "qol_no_policy": qol_no_policy(F, period),
        }
        if period == "2026":
            R["periods"][period]["pca_frames_raw"] = pca(fr)
    return R


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="output")
    ap.add_argument("--s6", default=s6_source.DEFAULT_S6)
    ap.add_argument("--out", default="output/s8/yanxun/model_b_numbers.json")
    a = ap.parse_args()
    res = {}
    for scope, d in (("heldout", "model_b"), ("full", "model_b_full")):
        F = s6_source.load(a.root, a.s6, scope)
        res[scope] = summarize(Path(a.root) / "s8/yanxun" / d, F)
    Path(a.out).write_text(json.dumps(_clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    print("已寫入", a.out)


if __name__ == "__main__":
    main()

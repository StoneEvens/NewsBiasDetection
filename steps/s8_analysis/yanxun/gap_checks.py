"""方法文件第 1 章尚未檢驗、用現有檔案就能補的項目（彥勳，2026-12-06）。說明與方法：docs/evaluation/chapter1_gaps.md。

在 repo 根目錄執行（output/ 放 2026-12-03 共用資料包、output/s6 的 S6 原型）：

    python -m steps.s8_analysis.yanxun.gap_checks

不需要分數矩陣（--scope full 除外），幾秒到一兩分鐘。框架判斷與 chain_eval.py 相同（s6_source.py，--scope、--s6）。
結果寫到 output/s8/yanxun/：

    f_topic_diversity.csv       RQ3：各議題、各「議題 x 媒體」的框架多元性
    f_cross_outlet.csv          RQ3：同一議題下，多讀一家媒體能多看到多少框架（每對媒體）
    g_bootstrap.csv             信度：重抽文章後，媒體與整體的差的 95% 區間
    g_threshold.csv             信度：門檻上下調整後，媒體差異是否維持
    h_frame_sources.csv         效度：每個框架的訓練文章是否集中在少數議題或媒體
    i_no_frame.csv              效度：無政策議題的文章被判幾個框架，與 LLM 標籤比較
    j_topic_words_cook.csv      可解釋性：框架樣貌有多少來自主題（Cook，人工標籤）
    gap_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.frames import FRAME_NAMES
from steps.s8_analysis.yanxun import s6_source

FRAMES = sorted(FRAME_NAMES)
K = len(FRAMES)
NO_POLICY = "無政策議題／其他"


def entropy(p):
    """Shannon 熵（自然對數）；p 會先正規化。"""
    p = np.asarray(p, dtype=float)
    p = p[p > 0] / p.sum() if p.sum() > 0 else p
    return float(-(p * np.log(p)).sum()) if len(p) else 0.0


def frame_mix(P):
    """一組文章的「框架組成」：每個框架被判有的次數占全部判定次數的比例（多標籤，一篇可算多次）。"""
    c = P.sum(0).astype(float)
    return c / c.sum() if c.sum() > 0 else c


def js_divergence(p, q):
    m = (p + q) / 2
    return entropy(m) - (entropy(p) + entropy(q)) / 2


# ----------------------------------------------------------------- F. RQ3 多元性 ----
def topic_diversity(meta, P, min_n=200, min_cell=100):
    rows = []
    for t, g in meta[meta["topic"].notna()].groupby("topic"):
        if len(g) < min_n:
            continue
        idx = g.index.to_numpy()
        H = entropy(frame_mix(P[idx]))
        rows.append({"topic": t, "outlet": "ALL", "articles": len(idx), "entropy": H,
                     "effective_frames": np.exp(H), "evenness": H / np.log(K),
                     "frames_per_article": P[idx].sum(1).mean()})
        for o, go in g.groupby("outlet"):
            if len(go) < min_cell:
                continue
            j = go.index.to_numpy()
            Ho = entropy(frame_mix(P[j]))
            rows.append({"topic": t, "outlet": o, "articles": len(j), "entropy": Ho, "effective_frames": np.exp(Ho),
                         "evenness": Ho / np.log(K), "frames_per_article": P[j].sum(1).mean()})
    return pd.DataFrame(rows)


def cross_outlet(meta, P, topics, min_cell=100):
    """同一議題下，一個讀者只讀媒體 A，或 A 與 B 各讀一半：
    gain = 熵(A、B 平均組成) - 熵(A 的組成)：多讀 B 讓看到的框架組成多元多少；
    jsd = A 與 B 組成的 Jensen-Shannon 散度：兩家切入角度差多少（0 = 一樣）。"""
    rows = []
    for t in topics:
        g = meta[meta["topic"] == t]
        mixes = {o: frame_mix(P[go.index.to_numpy()]) for o, go in g.groupby("outlet") if len(go) >= min_cell}
        for a, pa in mixes.items():
            for b, pb in mixes.items():
                if a == b:
                    continue
                rows.append({"topic": t, "read": a, "add": b, "gain": entropy((pa + pb) / 2) - entropy(pa),
                             "jsd": js_divergence(pa, pb)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ G. 媒體結論的穩定性 ----
def outlet_diff(meta, P):
    overall = P.mean(0)
    out = {}
    for o, g in meta.groupby("outlet"):
        out[o] = 100 * (P[g.index.to_numpy()].mean(0) - overall)
    return pd.DataFrame(out, index=FRAMES).T          # 媒體 x 框架，百分點


def bootstrap(meta, P, n_boot=200, seed=42):
    """每家媒體內有放回重抽文章（篇數不變），重算媒體與整體的差。"""
    rng = np.random.default_rng(seed)
    base = outlet_diff(meta, P)
    groups = [meta.index[meta["outlet"] == o].to_numpy() for o in base.index]
    Pf = P.astype(np.float64)
    boots = []
    for _ in range(n_boot):
        draws = [rng.choice(v, len(v)) for v in groups]
        means = np.array([Pf[d].mean(0) for d in draws])
        overall = np.concatenate([Pf[d] for d in draws]).mean(0)
        boots.append(100 * (means - overall))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    rows = []
    for i, o in enumerate(base.index):
        for k, f in enumerate(FRAMES):
            rows.append({"outlet": o, "frame": f, "diff_pp": base.iat[i, k], "low": lo[i, k], "high": hi[i, k],
                         "excludes_zero": bool(lo[i, k] > 0 or hi[i, k] < 0)})
    return pd.DataFrame(rows)


def threshold_shift(meta, S, cut, factors=(0.8, 0.9, 1.1, 1.2), min_pp=2.0):
    """每個框架的門檻改成讓被判有的比例變為原本的 factor 倍（用分數的分位數），重算媒體差異，
    與原本比較：相關、原本 |差| >= min_pp 的格子裡方向翻轉幾格。"""
    P0 = S >= cut[None, :]
    base = outlet_diff(meta, P0)
    share = P0.mean(0)
    big = base.abs() >= min_pp
    rows = []
    for fac in factors:
        c = np.array([np.quantile(S[:, k], 1 - min(share[k] * fac, 0.999)) for k in range(K)])
        d = outlet_diff(meta, S >= c[None, :]).loc[base.index, FRAMES]
        rows.append({"share_factor": fac, "corr_with_original": float(np.corrcoef(base.values.ravel(), d.values.ravel())[0, 1]),
                     "cells_abs_diff_ge_2pp": int(big.values.sum()),
                     "sign_flips_in_those_cells": int((np.sign(d.values) != np.sign(base.values))[big.values].sum()),
                     "max_abs_change_pp": float(np.abs(d.values - base.values).max())})
    return pd.DataFrame(rows)


# --------------------------------------------------------- H. 框架樣貌的文章來源 ----
def frame_sources(meta, L):
    """用訓練標籤（LLM 標籤）裡有這個框架的文章，看它們的議題與媒體分布：
    最大議題占比、有效議題數 exp(熵)、與全部文章的有效議題數比較；媒體同理。"""
    m = meta[meta["topic"].notna()]
    idx = m.index.to_numpy()
    all_topics = m["topic"].value_counts(normalize=True)
    eff_all = np.exp(entropy(all_topics.values))
    rows = []
    for k, f in enumerate(FRAMES):
        pos = idx[L[idx, k] == 1]
        tv = m.loc[pos, "topic"].value_counts(normalize=True)
        ov = meta.loc[pos, "outlet"].value_counts(normalize=True)
        rows.append({"frame": f, "articles_with_frame": len(pos), "top_topic": tv.index[0], "top_topic_share": tv.iat[0],
                     "top_topic_share_in_all": all_topics.get(tv.index[0], 0.0),
                     "effective_topics": np.exp(entropy(tv.values)), "effective_topics_all_articles": eff_all,
                     "top_outlet": ov.index[0], "top_outlet_share": ov.iat[0]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ I. 沒有框架的文章 ----
def no_frame(meta, P, L):
    rows = []
    for name, mask in (("無政策議題", meta["topic"] == NO_POLICY),
                       ("政策議題（兩模型一致）", meta["topic"].notna() & (meta["topic"] != NO_POLICY)),
                       ("全部", pd.Series(True, index=meta.index))):
        idx = meta.index[mask].to_numpy()
        rows.append({"group": name, "articles": len(idx),
                     "frames_per_article_model": P[idx].sum(1).mean(), "frames_per_article_llm": L[idx].sum(1).mean(),
                     "zero_frames_model": (P[idx].sum(1) == 0).mean(), "zero_frames_llm": (L[idx].sum(1) == 0).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------- J. 框架樣貌有多少來自主題 ----
def topic_words_cook(cook_s6):
    """S6 的 frame_profiles.csv（Cook 文章、人工標籤）有每個框架每條軸的整體差 d 與主題內差 within_topic_d。
    每個框架：兩者在全部軸上的相關（高 = 樣貌不靠主題）、主題內差的大小占整體差的比例（向量長度比）。"""
    p = pd.read_csv(Path(cook_s6) / "frame_profiles.csv", encoding="utf-8-sig")
    p = p[(p["score"] == "bias") & p["within_topic_d"].notna()]
    rows = []
    for f, g in p.groupby("frame"):
        d, w = g["d"].to_numpy(), g["within_topic_d"].to_numpy()
        top = np.argsort(-np.abs(d))[:20]
        rows.append({"frame": f, "axes": len(g), "corr_d_within": float(np.corrcoef(d, w)[0, 1]),
                     "within_over_d_norm": float(np.linalg.norm(w) / np.linalg.norm(d)),
                     "top20_same_sign": int((np.sign(d[top]) == np.sign(w[top])).sum()),
                     "top20_within_over_d": float(np.median(w[top] / d[top]))})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="output")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=200)
    s6_source.add_args(ap)
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "s8" / "yanxun"
    out.mkdir(parents=True, exist_ok=True)
    save = lambda df, n: df.round(4).to_csv(out / n, index=False, encoding="utf-8-sig")  # noqa: E731

    F = s6_source.load(root, a.s6, a.scope)
    meta, P, L, S, cut = F.meta, F.P, F.L, F.S, F.model.cut

    F1 = topic_diversity(meta, P)
    save(F1, "f_topic_diversity.csv")
    main_topics = [t for t in meta["topic"].value_counts().index if t != NO_POLICY][:6]
    F2 = cross_outlet(meta, P, main_topics)
    save(F2, "f_cross_outlet.csv")
    G1 = bootstrap(meta, P, a.boot)
    save(G1, "g_bootstrap.csv")
    G2 = threshold_shift(meta, S, cut)
    save(G2, "g_threshold.csv")
    H = frame_sources(meta, L)
    save(H, "h_frame_sources.csv")
    I = no_frame(meta, P, L)
    save(I, "i_no_frame.csv")
    J = topic_words_cook(a.cook_s6)
    save(J, "j_topic_words_cook.csv")

    allrow = F1[F1["outlet"] == "ALL"]
    big = G1[G1["diff_pp"].abs() >= 2]
    summary = {
        "source": F.source, "articles": int(len(meta)),
        "topics_effective_frames": dict(zip(allrow["topic"], allrow["effective_frames"].round(2))),
        "bootstrap_cells_abs_ge_2pp": int(len(big)), "bootstrap_those_excluding_zero": int(big["excludes_zero"].sum()),
        "threshold_min_corr": float(G2["corr_with_original"].min()),
        "threshold_total_sign_flips": int(G2["sign_flips_in_those_cells"].sum()),
        "no_frame": I.round(3).to_dict(orient="records"),
        "cross_outlet_best_pair_per_topic": {t: g.sort_values("jsd", ascending=False).iloc[0][["read", "add", "jsd"]].to_dict()
                                             for t, g in F2.groupby("topic")},
    }
    (out / "gap_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()

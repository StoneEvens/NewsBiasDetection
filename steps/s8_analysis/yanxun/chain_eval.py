"""報告論證鏈的評估（彥勳，2026-12-06）。說明與結果：docs/evaluation/logic_chain.md。

在 repo 根目錄執行（output/ 放 2026-12-03 共用資料包與 output/s6 的 S6 原型）：

    python -m steps.s8_analysis.yanxun.chain_eval

只讀檔案，不 import 其他步驟的程式。E6（測試集表現、文章層級可解釋性）由建幃負責，這裡只引用 S6 既有的
evaluation.csv，不另算。結果寫到 output/s8/yanxun/：

    a_labels.csv            環節 2 標籤可信：LLM 投票與 Cook 標注者（S4 benchmark.csv 的 test 切分）
    b_profiles.csv          環節 4 框架樣貌：E5 的信度與區辨效度（output/e5/）
    c_frame_axes.csv        環節 5 框架層級可解釋性：每個框架最強的軸，Cook（人工）與 news（LLM 標籤）並列，
                            兩種排序：essence（S6 現在的 frame_essence_top20）與 contribution（essence x 權重，
                            這條軸對「有框架與沒框架文章的平均分數差」貢獻多少，各軸加總 = 分數差，與模型判斷一致）
    c_essence_vs_weights.csv  環節 5：描述用的 essence 與判斷用的權重是否一致
    d_outlet_frames.csv     環節 6 應用：各媒體的框架比例（模型與 LLM 標籤）及與整體的差
    d_outlet_topic_adjusted.csv  環節 6：扣掉各媒體議題組成後的框架差異
    d_outlet_topic_frames.csv    環節 6：主要議題內，各媒體的框架比例
    summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.frames import FRAME_NAMES

FRAMES = sorted(FRAME_NAMES)        # S6 的欄順序
COOK_N = 337                       # pooled 模型的前 337 列是 Cook，之後是我們的文章（S6 原型）


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


# ------------------------------------------------------------------ 環節 2：標籤可信 ----
def labels_credibility(root):
    b = pd.read_csv(root / "s4/llm_labels/benchmark.csv", encoding="utf-8-sig")
    t = b[b["split"] == "test"]
    rows = []
    for f in FRAMES + ["ALL"]:
        g = t[t["frame"] == f].set_index("source")
        vote = g.loc["vote (mean, share cut-offs)"]
        rows.append({"frame": f, "articles": int(vote["articles"]), "coders_present": int(vote["coders_present"]),
                     "vote_f1_vs_final": vote["f1"], "vote_f1_vs_coder1": vote["f1_vs_coder1"],
                     "vote_f1_vs_coder2": vote["f1_vs_coder2"],
                     "gptoss_f1": g.loc["openai/gpt-oss-20b|think_on", "f1"],
                     "gemma_f1": g.loc["google/gemma-4-31B-it|think_off", "f1"],
                     "coder1_vs_coder2": g.loc["coder 1 vs coder 2", "f1"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 環節 4：框架樣貌 ----
def profiles(root):
    out = []
    for name, label in (("cook_all_today", "cook（人工）"), ("news_all_today_all_full", "news（LLM 標籤）")):
        d = root / "e5" / name
        if not (d / "e5_frames.csv").exists():
            continue
        fr = pd.read_csv(d / "e5_frames.csv", encoding="utf-8-sig")
        fr.insert(0, "dataset", label)
        out.append(fr[["dataset", "frame", "n_pos", "boot_cos_median", "split_half_sb", "nearest_frame",
                       "nearest_cos", "gap", "partial_nearest_cos"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------- 環節 5：框架層級可解釋性 ----
def frame_axes(root, top=5):
    axes = pd.read_csv(root / "s5/s5_axes_v1.csv", encoding="utf-8-sig")
    rows = []
    for model, label in (("cook_coders", "cook（人工）"), ("pooled", "news（LLM 標籤）")):
        z = np.load(root / "s6/models" / f"{model}.npz")
        E, W = z["essence"], z["weights"]
        C = E * W                     # 每條軸對平均分數差的貢獻；加總 = E . W
        for k, f in enumerate(FRAMES):
            for method, order in (("essence", np.argsort(-np.abs(E[k]))), ("contribution", np.argsort(-C[k]))):
                for rank, j in enumerate(order[:top], 1):
                    pole = axes.at[j, "pole_pos"] if E[k, j] > 0 else axes.at[j, "pole_neg"]
                    rows.append({"frame": f, "labels": label, "ranking": method, "rank": rank,
                                 "axis_id": axes.at[j, "axis_id"], "toward": pole, "essence": _r(E[k, j], 3),
                                 "weight": _r(W[k, j], 3), "contribution_share": _r(C[k, j] / C[k].sum(), 4)})
    return pd.DataFrame(rows)


def essence_vs_weights(root, top=20):
    """essence 描述框架、權重（essence 乘共變異數反矩陣）才是判斷依據；兩者前 top 條軸重疊多少、方向是否一致。"""
    rows = []
    for model, label in (("cook_coders", "cook（人工）"), ("pooled", "news（LLM 標籤）")):
        z = np.load(root / "s6/models" / f"{model}.npz")
        E, W = z["essence"], z["weights"]
        C = E * W
        for k, f in enumerate(FRAMES):
            te, tw = np.argsort(-np.abs(E[k]))[:top], np.argsort(-np.abs(W[k]))[:top]
            pos = np.sort(C[k][C[k] > 0])[::-1]
            rk_e = pd.Series(E[k]).rank().values
            rk_w = pd.Series(W[k]).rank().values
            rows.append({"frame": f, "labels": label,
                         f"top{top}_overlap": len(set(te) & set(tw)),
                         "spearman_all_axes": _r(np.corrcoef(rk_e, rk_w)[0, 1], 3),
                         f"weight_sign_flipped_in_essence_top{top}": int((np.sign(E[k, te]) != np.sign(W[k, te])).sum()),
                         f"essence_top{top}_in_contribution_top{top}": len(set(te) & set(np.argsort(-C[k])[:top])),
                         "axes_negative_contribution_share": _r((C[k] < 0).mean(), 3),
                         "axes_for_half_of_positive_contribution": int(np.searchsorted(np.cumsum(pos) / pos.sum(), 0.5) + 1)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 環節 6：應用 ----
def predictions(root):
    """S6 原型 pooled 模型對我們文章的 out-of-fold 分數與門檻 -> 預測框架；同列的 LLM 標籤與文章資訊。"""
    z = np.load(root / "s6/models/pooled.npz")
    S, L, cut = z["train_scores"][COOK_N:], z["train_labels"][COOK_N:], z["cutoff"]
    rows = pd.read_csv(root / "s5/s5_score_rows_v1.csv", encoding="utf-8-sig")
    labelled = set()
    with open(root / "s4/s4_frames_llm_v2.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("frames_all") is not None:
                labelled.add(r["article_id"])
    meta = rows[rows["article_id"].isin(labelled)].reset_index(drop=True)
    if len(meta) != len(S):
        raise RuntimeError(f"文章數對不上：score_rows 有標籤 {len(meta)}，pooled {len(S)}")
    P = (S >= cut[None, :]).astype(int)
    top = {}
    with open(root / "s3/s3_topics_v1.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            top[r["article_id"]] = r.get("cap_label") if r.get("cap_code") is not None else None
    meta["topic"] = meta["article_id"].map(top)           # 只用兩模型一致的主題（cap_code 非空）
    return meta, P, L


def outlet_frames(meta, P, L):
    rows = []
    overall_p, overall_l = P.mean(0), L.mean(0)
    for o, idx in meta.groupby("outlet").groups.items():
        idx = np.asarray(list(idx))
        for k, f in enumerate(FRAMES):
            rows.append({"outlet": o, "articles": len(idx), "frame": f,
                         "share_model": P[idx, k].mean(), "share_llm": L[idx, k].mean(),
                         "diff_model_pp": 100 * (P[idx, k].mean() - overall_p[k]),
                         "diff_llm_pp": 100 * (L[idx, k].mean() - overall_l[k])})
    return pd.DataFrame(rows)


def topic_adjusted(meta, P, min_topic=200):
    """直接標準化：各媒體若照整體的「議題 x 框架」比例寫，預期的框架比例；實際減預期 = 議題組成以外的差異。
    只用兩模型一致且篇數 >= min_topic 的議題。"""
    m = meta[meta["topic"].notna()]
    keep = m["topic"].value_counts()
    keep = set(keep[keep >= min_topic].index)
    m = m[m["topic"].isin(keep)]
    idx_all = m.index.to_numpy()
    rate = {t: P[g.to_numpy()].mean(0) for t, g in m.groupby("topic").groups.items()}
    rows = []
    for o, g in m.groupby("outlet"):
        idx = g.index.to_numpy()
        actual = P[idx].mean(0)
        mix = g["topic"].value_counts(normalize=True)
        expected = sum(w * rate[t] for t, w in mix.items())
        overall = P[idx_all].mean(0)
        for k, f in enumerate(FRAMES):
            rows.append({"outlet": o, "articles": len(idx), "frame": f, "actual": actual[k], "expected_by_topic": expected[k],
                         "raw_diff_pp": 100 * (actual[k] - overall[k]),
                         "topic_mix_pp": 100 * (expected[k] - overall[k]),
                         "beyond_topic_pp": 100 * (actual[k] - expected[k])})
    return pd.DataFrame(rows), len(m), sorted(keep)


def outlet_topic_frames(meta, P, topics, min_cell=100):
    rows = []
    m = meta[meta["topic"].isin(topics)]
    for (t, o), g in m.groupby(["topic", "outlet"]):
        if len(g) < min_cell:
            continue
        sh = P[g.index.to_numpy()].mean(0)
        rows.append({"topic": t, "outlet": o, "articles": len(g), **{f: sh[k] for k, f in enumerate(FRAMES)}})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="output", help="資料包資料夾（扁平結構，含 s6、e5）")
    ap.add_argument("--out", help="輸出資料夾，預設 <root>/s8/yanxun")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "s8" / "yanxun"
    out.mkdir(parents=True, exist_ok=True)
    save = lambda df, n: df.round(4).to_csv(out / n, index=False, encoding="utf-8-sig")  # noqa: E731

    A = labels_credibility(root)
    save(A, "a_labels.csv")
    B = profiles(root)
    save(B, "b_profiles.csv")
    C1, C2 = frame_axes(root), essence_vs_weights(root)
    save(C1, "c_frame_axes.csv")
    save(C2, "c_essence_vs_weights.csv")

    meta, P, L = predictions(root)
    D1 = outlet_frames(meta, P, L)
    save(D1, "d_outlet_frames.csv")
    D2, n_topic, topics = topic_adjusted(meta, P)
    save(D2, "d_outlet_topic_adjusted.csv")
    main_topics = [t for t in meta["topic"].value_counts().index if t != "無政策議題／其他"][:6]
    D3 = outlet_topic_frames(meta, P, main_topics)
    save(D3, "d_outlet_topic_frames.csv")

    big = D1[D1["outlet"] != "ctinews"]
    summary = {
        "labels_test_ALL": A[A["frame"] == "ALL"].iloc[0].to_dict(),
        "essence_vs_weights_median_overlap": C2.groupby("labels")["top20_overlap"].median().to_dict(),
        "essence_vs_weights_median_spearman": C2.groupby("labels")["spearman_all_axes"].median().to_dict(),
        "articles_news": int(len(meta)),
        "model_share_equals_label_share": dict(zip(FRAMES, np.round(P.mean(0) - L.mean(0), 4).tolist())),
        "outlet_diff_corr_model_vs_llm": _r(np.corrcoef(D1["diff_model_pp"], D1["diff_llm_pp"])[0, 1], 3),
        "outlet_diff_corr_model_vs_llm_without_ctinews": _r(np.corrcoef(big["diff_model_pp"], big["diff_llm_pp"])[0, 1], 3),
        "topic_adjusted_articles": n_topic, "topic_adjusted_topics": topics,
        "share_of_outlet_variance_beyond_topic": _r((D2["beyond_topic_pp"] ** 2).sum() / (D2["raw_diff_pp"] ** 2).sum(), 3),
        "main_topics": main_topics,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()

"""媒體藍綠立場與框架、microframe、議題的關係（彥勳，2026-12-07）。說明與結果：docs/evaluation/lean_analysis.md。

藍綠標籤來自正常新聞 square.news 的研究方法頁（台大動態民意調查平台網路問卷，2026-10-19 到 20，
有效樣本 1,005 人）：受訪者對每家媒體政治立場的「印象」，換算成 -1（明顯偏藍）到 +1（明顯偏綠）取平均，
「不知道／沒接觸」不計。分組照站方的切點：低於 -0.3 偏藍、-0.3 到 +0.3 中間、高於 +0.3 偏綠。
數字存在同資料夾的 square_news_lean.csv。這是受訪者的認知，不是內容分析，也不是讀者的政治傾向。

在 repo 根目錄執行（讀 output/ 的資料包；分數矩陣約 760MB）：

    python -m steps.s8_analysis.yanxun.lean_analysis
    python -m steps.s8_analysis.yanxun.lean_analysis --pred-file <S6 Plan D 預測檔>   # 換成正式預測重跑
    python -m steps.s8_analysis.yanxun.lean_analysis --frames llm                      # 改用 S4 LLM 標籤

核心做法：只有 7 家媒體，藍綠和媒體完全綁在一起，文章層級的檢定會把同一家媒體的文章當成獨立樣本。
所以分析單位是媒體：每家媒體一個值（框架比例、議題比例、語意軸平均），7 家等權重。
    1. 媒體間的差異（平方和）拆成「藍綠組之間」與「同組媒體之間」，藍綠組之間的比例叫 lean_share。
    2. 對照：把 7 家媒體分成同樣大小（2、3、2）的所有分法共 105 種，lean_share 在其中排第幾、
       有多少分法大於等於它（p_perm，最小 1/105）。隨機分法的期望值約 1/3。
    3. 也算其他分組（S2 的 camp、公共媒體與通訊社對商業媒體、電視對非電視）與連續分數的 R 平方，
       以及所有二分法與 2-3-2 分法中解釋最多的是哪一種，回答「藍綠之外還有什麼」。
    4. 框架比例拆成議題組成與議題組成之外（直接標準化，與 chain_eval.py 相同），各自再拆藍綠。
    5. microframe：1,023 條軸每家媒體的平均（以全部文章的標準差為單位），原始與同議題內（扣掉議題平均）；
       以及同框架同議題內，每個框架依 |essence| 前 30 條軸。
    6. 文章重抽樣（每家媒體內，200 次）給框架與議題 lean_share 的區間。
期間：全部（2021-01 起，中天只有 2026）與只用 2026（7 家都有）。

輸出 output/s8/yanxun/lean/<期間>/：
    outlet_values_<量>.csv   每家媒體每個特徵的值
    features_<量>.csv        每個特徵：藍、中、綠平均、藍減綠、lean_share、p_perm、與連續分數的 Spearman、
                            同組媒體差最大的一對
    decomposition.csv        每個量：lean_share、隨機期望、p_perm、排名、其他分組、最佳分法、重抽樣區間
    best_partitions.csv      每個量：解釋最多的二分法與 2-3-2 分法前 5 名
    pair_gaps.csv            同組媒體兩兩之間差最大的特徵
output/s8/yanxun/lean/summary.json、lean_labels.csv
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

from common.frames import FRAME_NAMES

FRAMES = sorted(FRAME_NAMES)        # S6 的欄順序
COOK_N = 337                       # pooled 模型的前 337 列是 Cook
HERE = Path(__file__).resolve().parent
NO_POLICY = "無政策議題／其他"


# ------------------------------------------------------------------ 標籤與分組 ----
def lean_table():
    return pd.read_csv(HERE / "square_news_lean.csv", encoding="utf-8")


def groupings(lean):
    by = lambda col: [sorted(g["outlet"]) for _, g in lean.groupby(col)]  # noqa: E731
    outlets = sorted(lean["outlet"])
    pub = ["cna", "pts"]
    tv = sorted(lean.loc[lean["s2_medium"] == "tv", "outlet"])
    return {
        "square": by("square_group"),
        "s2_camp": by("s2_camp"),
        "public_wire_vs_commercial": [pub, [o for o in outlets if o not in pub]],
        "tv_vs_other": [tv, [o for o in outlets if o not in tv]],
    }


def partitions(items, sizes):
    """把 items 分成指定大小的組（組不分順序）的所有分法。"""
    items, out, seen = sorted(items), [], set()

    def rec(rem, sizes, acc):
        if not sizes:
            key = frozenset(acc)
            if key not in seen:
                seen.add(key)
                out.append([sorted(g) for g in acc])
            return
        for c in combinations(sorted(rem), sizes[0]):
            rec(rem - set(c), sizes[1:], acc + [frozenset(c)])

    rec(set(items), sorted(sizes), [])
    return out


def all_two_splits(items):
    items = sorted(items)
    out = []
    for r in range(1, len(items) // 2 + 1):
        for c in combinations(items, r):
            rest = [o for o in items if o not in c]
            if r * 2 == len(items) and c[0] != items[0]:
                continue
            out.append([list(c), rest])
    return out


def between_within(Y, groups):
    """Y：媒體 x 特徵（媒體等權重）。回傳每個特徵的組間平方和與總平方和。"""
    D = Y - Y.mean(axis=0)
    tot = (D ** 2).sum(axis=0).to_numpy()
    btw = sum(len(g) * (D.loc[g].mean(axis=0).to_numpy() ** 2) for g in groups)
    return btw, tot


def share(Y, groups):
    b, t = between_within(Y, groups)
    return b.sum() / max(t.sum(), 1e-18), b / np.maximum(t, 1e-18)


def evaluate(Y, groups):
    """一種分組：lean_share、同大小所有分法下的隨機期望、p_perm、排名。"""
    obs, per = share(Y, groups)
    alts = partitions(Y.index, [len(g) for g in groups])
    sims = np.array([share(Y, p)[0] for p in alts])
    per_sims = np.array([share(Y, p)[1] for p in alts])
    return {"share": obs, "null_mean": sims.mean(), "p_perm": (sims >= obs - 1e-12).mean(),
            "rank": int((sims > obs + 1e-12).sum() + 1), "n_partitions": len(alts),
            "per_feature": per, "per_feature_p": (per_sims >= per[None, :] - 1e-12).mean(axis=0)}


def score_r2(Y, score):
    """連續分數對每個特徵做簡單迴歸，加總的 R 平方（媒體層級）。"""
    x = score.loc[Y.index].to_numpy(float)
    x = x - x.mean()
    D = (Y - Y.mean(axis=0)).to_numpy()
    beta = x @ D / (x @ x)
    fit = np.outer(x, beta)
    return (fit ** 2).sum() / max((D ** 2).sum(), 1e-18)


def fmt(groups):
    return " | ".join("+".join(g) for g in groups)


# ------------------------------------------------------------------ 讀資料 ----
def _find(root, *cands):
    for c in cands:
        p = root / c
        if p.exists():
            return p
    raise FileNotFoundError(f"找不到 {cands[0]}（也試了 {cands[1:]}），用 --root 或對應參數指定")


def read_jsonl(path, fields):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["article_id"]] = tuple(r.get(f) for f in fields)
    return out


def top_k(P, S, cut, max_frames):
    """每篇只留超過門檻最多的前 max_frames 個（分數減門檻）。"""
    if not max_frames:
        return P.astype(np.int8)
    margin = np.where(P == 1, S - cut[None, :], -np.inf)
    rank = np.argsort(np.argsort(-margin, axis=1), axis=1)
    return ((P == 1) & (rank < max_frames)).astype(np.int8)


def load_scope(root, s6, scope, max_frames=None):
    """s6_source（2026-12-17）：回傳 meta、P（每篇最多 max_frames 個）與模型的 essence（換成 s5_axes_v1 的 1,023 欄）。"""
    from steps.s8_analysis.yanxun import s6_source
    F = s6_source.load(root, s6, scope)
    m = F.model
    n_axes = len(pd.read_csv(Path(root) / "s5/s5_axes_v1.csv", encoding="utf-8-sig"))
    E = np.zeros((len(FRAMES), n_axes))
    E[:, m.cols] = m.E
    return F.meta, top_k(F.P, F.S, m.cut, max_frames), E, F.source


def load(root, frames="model", pred_file=None, model="pooled", rows_path=None, max_frames=None):
    """回傳 meta（article_id、outlet、month、row、topic）與 P（篇數 x 14，0/1）。"""
    rows = pd.read_csv(rows_path or _find(root, "s5/s5_score_rows_v1.csv", "news/s5/s5_score_rows_v1.csv"),
                       encoding="utf-8-sig")
    s4 = read_jsonl(_find(root, "s4/s4_frames_llm_v2.jsonl", "news/s4/s4_frames_llm_v2.jsonl"), ["frames_all", "frames"])
    if pred_file:
        pf = Path(pred_file)
        pr = pd.read_json(pf, lines=True) if pf.suffix in (".jsonl", ".json") else pd.read_csv(pf, encoding="utf-8-sig")
        if "pred_frames" in pr.columns:
            pf_ = pr["pred_frames"].apply(lambda v: json.loads(v) if isinstance(v, str) else (v or []))
            M = np.array([[int(f in s) for f in FRAMES] for s in pf_], dtype=np.int8)
        else:
            M = pr[FRAMES].to_numpy().astype(np.int8)
        pr = pd.DataFrame(M, columns=FRAMES).assign(article_id=pr["article_id"].to_numpy())
        meta = rows.merge(pr, on="article_id", how="inner")
        P = meta[FRAMES].to_numpy(np.int8)
        meta = meta.drop(columns=FRAMES)
    elif frames == "llm":
        meta = rows[rows["article_id"].map(lambda a: a in s4 and s4[a][0] is not None)].reset_index(drop=True)
        col = 1 if max_frames == 3 else 0          # S4 的 frames 是依平均強度取前 3 個（D-022）；其他值用 frames_all
        P = np.array([[int(f in s4[a][col]) for f in FRAMES] for a in meta["article_id"]], dtype=np.int8)
    else:
        z = np.load(_find(root, f"s6/models/{model}.npz", f"news/s6/models/{model}.npz"))
        S, cut = z["train_scores"][COOK_N:], z["cutoff"]
        meta = rows[rows["article_id"].map(lambda a: a in s4 and s4[a][0] is not None)].reset_index(drop=True)
        if len(meta) != len(S):
            raise RuntimeError(f"文章數對不上：score_rows 有標籤 {len(meta)}，{model} {len(S)}；請改用 --pred-file")
        P = (S >= cut[None, :]).astype(np.int8)
        if max_frames:                              # 每篇只留超過門檻最多的前 max_frames 個（分數減門檻）
            margin = np.where(P == 1, S - cut[None, :], -np.inf)
            rank = np.argsort(np.argsort(-margin, axis=1), axis=1)
            P = (P == 1) & (rank < max_frames)
            P = P.astype(np.int8)
    top = read_jsonl(_find(root, "s3/s3_topics_v1.jsonl", "news/s3/s3_topics_v1.jsonl"), ["cap_code", "cap_label"])
    meta["topic"] = meta["article_id"].map(lambda a: top.get(a, (None, None))[1] if top.get(a, (None,))[0] is not None else None)
    return meta.reset_index(drop=True), P


# ------------------------------------------------------------------ 媒體層級的量 ----
def frame_values(meta, P, min_topic=200):
    """每家媒體：框架比例（raw）、議題組成預期（topic_mix）、議題組成之外（beyond_topic，實際減預期）。
    後兩者只用兩模型一致且篇數 >= min_topic 的議題。"""
    raw = pd.DataFrame(P).groupby(meta["outlet"].to_numpy()).mean()
    raw.columns = FRAMES
    m = meta[meta["topic"].notna()]
    vc = m["topic"].value_counts()
    m = m[m["topic"].isin(vc[vc >= min_topic].index)]
    Pm = P[m.index.to_numpy()]
    rate = pd.DataFrame(Pm).groupby(m["topic"].to_numpy()).mean()
    mix = pd.crosstab(m["outlet"], m["topic"], normalize="index")[rate.index]
    expected = pd.DataFrame(mix.to_numpy() @ rate.to_numpy(), index=mix.index, columns=FRAMES)
    actual = pd.DataFrame(Pm).groupby(m["outlet"].to_numpy()).mean()
    actual.columns = FRAMES
    return {"frames_raw": 100 * raw, "frames_topic_adj_actual": 100 * actual,
            "frames_topic_mix": 100 * expected, "frames_beyond_topic": 100 * (actual - expected)}


def topic_values(meta):
    m = meta[meta["topic"].notna()]
    return {"topics": 100 * pd.crosstab(m["outlet"], m["topic"], normalize="index"),
            "topics_policy_only": 100 * pd.crosstab(m.loc[m["topic"] != NO_POLICY, "outlet"],
                                                    m.loc[m["topic"] != NO_POLICY, "topic"], normalize="index")}


def group_sums(B, rows, codes, n_groups, cols=None, chunk=20000):
    """依 codes 把 B[rows] 加總：回傳 n_groups x 軸數 的和與篇數。"""
    k = B.shape[1] if cols is None else len(cols)
    out = np.zeros((n_groups, k))
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        X = np.asarray(B[r], dtype=np.float64)
        if cols is not None:
            X = X[:, cols]
        c = codes[s:s + chunk]
        G = sparse.csr_matrix((np.ones(len(c)), (c, np.arange(len(c)))), shape=(n_groups, len(c)))
        out += G @ X
    return out, np.bincount(codes, minlength=n_groups)


def axis_values(meta, B, axes, mu, sd):
    """每家媒體在每條軸的平均（標準差單位）：原始與同議題內（扣掉各議題的全體平均）。"""
    outlets = sorted(meta["outlet"].unique())
    o_idx = meta["outlet"].map({o: i for i, o in enumerate(outlets)}).to_numpy()
    rows = meta["row"].to_numpy()
    order = np.argsort(rows)                          # 依列號讀，mmap 比較快
    sums, n = group_sums(B, rows[order], o_idx[order], len(outlets))
    raw = pd.DataFrame((sums / n[:, None] - mu) / sd, index=outlets, columns=axes)

    m = meta["topic"].notna().to_numpy()
    topics = sorted(meta.loc[m, "topic"].unique())
    t_idx = meta.loc[m, "topic"].map({t: i for i, t in enumerate(topics)}).to_numpy()
    code = o_idx[m] * len(topics) + t_idx
    r2 = rows[m]
    order = np.argsort(r2)
    s2, n2 = group_sums(B, r2[order], code[order], len(outlets) * len(topics))
    s2 = s2.reshape(len(outlets), len(topics), -1)
    n2 = n2.reshape(len(outlets), len(topics))
    t_mean = s2.sum(axis=0) / np.maximum(n2.sum(axis=0), 1)[:, None]          # 議題 x 軸
    within = (s2 - n2[:, :, None] * t_mean[None]).sum(axis=1) / n2.sum(axis=1)[:, None]
    return {"axes_raw": raw, "axes_within_topic": pd.DataFrame(within / sd, index=outlets, columns=axes)}


def within_frame_values(meta, P, B, axes, sd, E, n_axes=30):
    """同框架、同議題內，每家媒體在該框架 |essence| 前 n_axes 條軸的平均（扣掉議題平均，標準差單位）。"""
    outlets = sorted(meta["outlet"].unique())
    out = {}
    m_topic = meta["topic"].notna().to_numpy()
    topics = sorted(meta.loc[m_topic, "topic"].unique())
    tmap = {t: i for i, t in enumerate(topics)}
    omap = {o: i for i, o in enumerate(outlets)}
    for k, f in enumerate(FRAMES):
        sel = np.flatnonzero(m_topic & (P[:, k] == 1))
        cols = np.argsort(-np.abs(E[k]))[:n_axes]
        code = np.array([omap[o] * len(topics) + tmap[t] for o, t in
                         zip(meta["outlet"].to_numpy()[sel], meta["topic"].to_numpy()[sel])])
        rows = meta["row"].to_numpy()[sel]
        order = np.argsort(rows)
        s, n = group_sums(B, rows[order], code[order], len(outlets) * len(topics), cols=cols)
        s = s.reshape(len(outlets), len(topics), -1)
        n = n.reshape(len(outlets), len(topics))
        t_mean = s.sum(axis=0) / np.maximum(n.sum(axis=0), 1)[:, None]
        w = (s - n[:, :, None] * t_mean[None]).sum(axis=1) / np.maximum(n.sum(axis=1), 1)[:, None] / sd[cols]
        pole = [axes.at[j, "pole_pos"] if E[k, j] > 0 else axes.at[j, "pole_neg"] for j in cols]
        df = pd.DataFrame(w, index=outlets, columns=[f"{axes.at[j, 'axis_id']}→{p}" for j, p in zip(cols, pole)])
        out[f"within_frame:{f}"] = (df, n.sum(axis=1))
    return out


# ------------------------------------------------------------------ 彙整 ----
def feature_table(Y, ev, lean):
    g = lean.set_index("outlet")
    grp = g["square_group"].loc[Y.index]
    rows = []
    for j, c in enumerate(Y.columns):
        v = Y[c]
        gm = v.groupby(grp).mean()
        rho = spearmanr(g["square_score"].loc[Y.index], v).statistic if v.std() > 0 else np.nan
        # 同組媒體差最大的一對
        best = (0.0, "")
        for _, gg in g.loc[Y.index].groupby("square_group"):
            for a, b in combinations(sorted(gg.index), 2):
                if abs(v[a] - v[b]) > best[0]:
                    best = (abs(v[a] - v[b]), f"{a}-{b}" if v[a] >= v[b] else f"{b}-{a}")
        rows.append({"feature": c, "blue": gm.get("偏藍"), "middle": gm.get("中間"), "green": gm.get("偏綠"),
                     "blue_minus_green": gm.get("偏藍") - gm.get("偏綠"), "range_outlets": v.max() - v.min(),
                     "between_outlet_ss": ((v - v.mean()) ** 2).sum(),
                     "lean_share": ev["per_feature"][j], "p_perm": ev["per_feature_p"][j], "spearman_score": rho,
                     "largest_within_group_pair": best[1], "largest_within_group_gap": best[0],
                     **{f"v_{o}": v[o] for o in Y.index}})
    return pd.DataFrame(rows).sort_values("between_outlet_ss", ascending=False)


def pair_gaps(Y, lean, measure, top=8):
    g = lean.set_index("outlet")
    rows = []
    for grp, gg in g.loc[Y.index].groupby("square_group"):
        for a, b in combinations(sorted(gg.index), 2):
            d = (Y.loc[a] - Y.loc[b])
            for c in d.abs().sort_values(ascending=False).index[:top]:
                rows.append({"measure": measure, "group": grp, "pair": f"{a} vs {b}", "feature": c,
                             a: Y.at[a, c], b: Y.at[b, c], "diff_a_minus_b": d[c]})
    return rows


def best_partitions(Y, top=5):
    rows = []
    for kind, parts in (("2-split", all_two_splits(Y.index)), ("2-3-2", partitions(Y.index, [2, 3, 2]))):
        sc = sorted(((share(Y, p)[0], fmt(p)) for p in parts), reverse=True)[:top]
        rows += [{"kind": kind, "rank": i + 1, "partition": p, "share": s} for i, (s, p) in enumerate(sc)]
    return rows


def bootstrap_shares(meta, P, groups_sq, reps=200, seed=42):
    rng = np.random.default_rng(seed)
    idx_by = {o: g.index.to_numpy() for o, g in meta.groupby("outlet")}
    res = {k: [] for k in ("frames_raw", "frames_beyond_topic", "frames_topic_mix", "topics")}
    for _ in range(reps):
        take = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by.values()])
        m = meta.loc[take].reset_index(drop=True)
        V = {**frame_values(m, P[take]), **topic_values(m)}
        for k in res:
            res[k].append(share(V[k], groups_sq)[0])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}


def run_period(meta, P, B, axes_df, mu, sd, E, lean, out, label, reps, n_axes):
    out.mkdir(parents=True, exist_ok=True)
    G = groupings(lean)
    score = lean.set_index("outlet")["square_score"]
    V = {**frame_values(meta, P), **topic_values(meta)}
    counts = meta["outlet"].value_counts()
    if B is not None:
        V.update(axis_values(meta, B, axes_df["axis_id"].tolist(), mu, sd))
    wf = within_frame_values(meta, P, B, axes_df, sd, E, n_axes) if (B is not None and E is not None) else {}

    dec, best, pairs = [], [], []
    def one(name, Y, extra=None):
        Y = Y.loc[sorted(Y.index)].fillna(0.0)
        ev = {k: evaluate(Y, g) for k, g in G.items()}
        sq = ev["square"]
        row = {"period": label, "measure": name, "features": Y.shape[1], "total_ss": float(((Y - Y.mean(axis=0)) ** 2).to_numpy().sum()),
               "lean_share": sq["share"], "null_mean": sq["null_mean"], "p_perm": sq["p_perm"],
               "rank_among_232": f"{sq['rank']}/{sq['n_partitions']}", "score_r2": score_r2(Y, score),
               **{f"{k}_share": ev[k]["share"] for k in G if k != "square"},
               **{f"{k}_p": ev[k]["p_perm"] for k in G if k != "square"}}
        # 每個特徵單獨檢定時，p_perm <= 0.05 的比例（隨機約 5%）
        row["features_p05_share"] = float((sq["per_feature_p"] <= 0.05).mean())
        # 只看四家藍綠媒體（中間組拿掉）：藍綠之間 vs 同陣營兩家之間；2 對 2 只有 3 種分法
        camps = [sorted(lean.loc[lean["square_group"] == c, "outlet"]) for c in ("偏藍", "偏綠")]
        part = [o for o in Y.index if o in camps[0] + camps[1]]
        if len(part) == 4:
            Y4 = Y.loc[part]
            s4 = share(Y4, camps)[0]
            alt = [share(Y4, p)[0] for p in partitions(part, [2, 2])]
            row["partisan4_share"] = s4
            row["partisan4_rank"] = f"{int(sum(x > s4 + 1e-12 for x in alt)) + 1}/{len(alt)}"
        bp = best_partitions(Y)
        row["best_232"] = next(b["partition"] for b in bp if b["kind"] == "2-3-2")
        row["best_232_share"] = next(b["share"] for b in bp if b["kind"] == "2-3-2")
        row["best_2split"] = next(b["partition"] for b in bp if b["kind"] == "2-split")
        row["best_2split_share"] = next(b["share"] for b in bp if b["kind"] == "2-split")
        if extra:
            row.update(extra)
        dec.append(row)
        best.extend({"period": label, "measure": name, **b} for b in bp)
        pairs.extend(pair_gaps(Y, lean, name))
        return Y, sq

    for name, Y in V.items():
        Y, sq = one(name, Y)
        Y.round(5).to_csv(out / f"outlet_values_{name}.csv", encoding="utf-8-sig")
        feature_table(Y, sq, lean).round(5).to_csv(out / f"features_{name}.csv", index=False, encoding="utf-8-sig")
    wf_rows = []
    for name, (Y, n) in wf.items():
        Yk, sq = one(name, Y, {"articles": int(n.sum()), "min_outlet_articles": int(n.min())})
        ft = feature_table(Yk, sq, lean)
        ft.insert(0, "frame", name.split(":", 1)[1])
        wf_rows.append(ft)
    if wf_rows:
        pd.concat(wf_rows).round(5).to_csv(out / "features_within_frame.csv", index=False, encoding="utf-8-sig")
        # 14 個框架合起來（每個框架的軸各自是特徵）
        Yall = pd.concat([Y.add_prefix(n.split(':', 1)[1] + '|') for n, (Y, _) in wf.items()], axis=1)
        one("within_frame_all", Yall)

    D = pd.DataFrame(dec)
    if reps:
        ci = bootstrap_shares(meta, P, G["square"], reps)
        D["boot_ci95"] = D["measure"].map(lambda m: f"{ci[m][0]:.3f}–{ci[m][1]:.3f}" if m in ci else "")
    D.round(4).to_csv(out / "decomposition.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(best).round(4).to_csv(out / "best_partitions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).round(4).to_csv(out / "pair_gaps.csv", index=False, encoding="utf-8-sig")

    # 議題組成之外占原始差異的比例（與 chain_eval 的 81/19 同一算法，但媒體等權重）
    raw, bey = V["frames_topic_adj_actual"], V["frames_beyond_topic"]
    beyond_share = float(((bey - bey.mean(axis=0)) ** 2).to_numpy().sum() / ((raw - raw.mean(axis=0)) ** 2).to_numpy().sum())
    return D, {"articles": int(len(meta)), "articles_by_outlet": counts.to_dict(), "beyond_topic_share_of_frame_ss": beyond_share}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="output", help="資料包資料夾（扁平結構；Plan D 的 news/ 子資料夾也會找）")
    ap.add_argument("--out", help="輸出資料夾，預設 <root>/s8/yanxun/lean")
    ap.add_argument("--frames", choices=["model", "llm"], default="model",
                    help="框架來源：S6 模型（預設，pooled 的 out-of-fold 分數加門檻）或 S4 LLM 標籤")
    ap.add_argument("--model", default="pooled", help="S6 模型檔名（s6/models/<名>.npz），也提供 essence")
    ap.add_argument("--pred-file", help="S6 正式預測檔（csv 或 jsonl）：article_id 加 pred_frames（框架名稱的清單）"
                                        "或 14 個框架欄（0/1）；有給就不讀模型的 train_scores")
    ap.add_argument("--rows", help="s5_score_rows 檔（預設在 <root>/s5/ 找）")
    ap.add_argument("--scope", choices=["heldout", "full", "prototype", "legacy"], default="heldout",
                    help="框架判斷來源（s6_source.py）：heldout S6 交付的 valid+test（預設）、full ours 全期、"
                         "prototype 12/6 原型；legacy 照舊讀 <root>/s6/models/<--model>.npz 或 --pred-file")
    ap.add_argument("--s6", default="output/s6_no_topic", help="S6 資料夾（--scope 用）")
    ap.add_argument("--bias", help="s5_bias 分數矩陣（預設在 <root>/s5/ 找）；給 none 不跑 microframe")
    ap.add_argument("--periods", default="all,2026", help="逗號分隔：all（全部）或年份，例如 2026")
    ap.add_argument("--max-frames", type=int, default=3,
                    help="每篇最多幾個框架，依分數超過門檻的幅度取前幾個（預設 3，與標注規則 MAX_FRAMES_PER_ARTICLE 相同；0 不限）")
    ap.add_argument("--split", help="只用這些切分（逗號分隔，例如 test 或 valid,test）；預設全部")
    ap.add_argument("--n-axes", type=int, default=30, help="同框架內每個框架看 |essence| 前幾條軸")
    ap.add_argument("--reps", type=int, default=200, help="文章重抽樣次數（0 不做）")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "s8" / "yanxun" / "lean"
    out.mkdir(parents=True, exist_ok=True)

    lean = lean_table()
    lean.to_csv(out / "lean_labels.csv", index=False, encoding="utf-8-sig")
    E_scope, src = None, None
    if a.frames == "model" and a.scope != "legacy" and not a.pred_file:
        meta, P, E_scope, src = load_scope(root, a.s6, a.scope, a.max_frames)
    else:
        meta, P = load(root, a.frames, a.pred_file, a.model, a.rows, a.max_frames)
    print("每篇框架數分布：", dict(zip(*np.unique(P.sum(axis=1), return_counts=True))))
    if a.split:
        keep = meta["split"].isin(a.split.split(",")).to_numpy()
        meta, P = meta[keep].reset_index(drop=True), P[keep]
    B = E = mu = sd = axes_df = None
    if a.bias != "none":
        B = np.load(a.bias or _find(root, "s5/s5_bias_v1.npy", "news/s5/s5_bias_v1.npy"), mmap_mode="r")
        axes_df = pd.read_csv(_find(root, "s5/s5_axes_v1.csv", "news/s5/s5_axes_v1.csv"), encoding="utf-8-sig")
        rows = np.sort(meta["row"].to_numpy())
        s, ss = np.zeros(B.shape[1]), np.zeros(B.shape[1])
        for i in range(0, len(rows), 20000):               # 全部文章的平均與標準差（不依賴模型的 mu、sd）
            X = np.asarray(B[rows[i:i + 20000]], dtype=np.float64)
            s += X.sum(axis=0)
            ss += (X ** 2).sum(axis=0)
        mu = s / len(rows)
        sd = np.sqrt(np.maximum(ss / len(rows) - mu ** 2, 1e-18))
        if E_scope is not None:
            E = E_scope
        else:
            try:
                E = np.load(_find(root, f"s6/models/{a.model}.npz", f"news/s6/models/{a.model}.npz"))["essence"]
            except FileNotFoundError:
                print("找不到模型的 essence，略過同框架內的軸")

    summary = {"label_source": "square.news/methodology（台大動態民意調查平台，2026-10-19–20，有效樣本 1,005）",
               "cutoffs": "score < -0.3 偏藍；-0.3..+0.3 中間；> +0.3 偏綠",
               "frames_source": src or a.pred_file or (f"S6 {a.model} out-of-fold" if a.frames == "model" else "S4 LLM frames_all"),
               "split": a.split or "all", "max_frames": a.max_frames, "periods": {}}
    allD = []
    for per in a.periods.split(","):
        m = meta if per == "all" else meta[meta["month"].astype(str).str.startswith(per)]
        D, info = run_period(m.reset_index(drop=True), P[m.index.to_numpy()], B, axes_df, mu, sd, E, lean,
                             out / per, per, a.reps, a.n_axes)
        allD.append(D)
        summary["periods"][per] = {**info, **{r["measure"]: {k: (round(v, 4) if isinstance(v, float) else v)
                                                              for k, v in r.items() if k not in ("period", "measure")}
                                              for r in D.to_dict("records") if not r["measure"].startswith("within_frame:")}}
        print(D[["measure", "lean_share", "null_mean", "p_perm", "rank_among_232", "score_r2", "s2_camp_share",
                 "public_wire_vs_commercial_share", "best_2split", "best_2split_share"]].round(3).to_string(index=False))
    pd.concat(allD).round(4).to_csv(out / "decomposition_all_periods.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()

"""S8（彥勳）各分析共用的「框架判斷從哪來」（2026-12-17，S6 資料更新後）。

三種來源（`--scope`），都只讀檔案，不 import S6 的程式：

    heldout    S6 交付的判斷結果 s6_predictions_v<n>.jsonl（預設，最新一版）：最終模型（ours_context，
               字詞權重與修飾詞）對它沒學過的 valid、test 文章的分數與 pred_frames。2025-03 到 2026-10，
               56,336 篇，7 家都有（中天 4,336 篇全部在這段）。
    full       S6 的 ours（main，沒有字詞權重）：train 用模型檔存的 out-of-fold 分數，valid、test 用
               ((x - mu) / sd) . weights 自己算（與 S6 predict 同一公式），門檻用 ours 的 cutoff。
               2021-01 到 2026-10，185,252 篇，用來和 12/6 的全期數字銜接。
    prototype  12/6 用的 S6 原型 pooled（Cook 337 篇 + 我們 185,252 篇，out-of-fold），新舊對照用。

S6 資料夾（`--s6`）預設 output/s6_no_topic（棨翔 12/16 的全量版本：essence today、ours 與 ours_context）；
原型在 output/s6-deprecated。Cook 的模型（cook_coders）與 frame_profiles.csv 只在原型資料夾（`--cook-s6`）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from common.frames import FRAME_NAMES

FRAMES = sorted(FRAME_NAMES)          # S6 的欄順序
COOK_N = 337                          # 原型 pooled 的前 337 列是 Cook
DEFAULT_S6 = "output/s6_no_topic"
DEFAULT_COOK_S6 = "output/s6-deprecated"
SCOPES = ("heldout", "full", "prototype")


@dataclass
class Model:
    name: str
    E: np.ndarray                     # essence，框架 x 模型的軸
    W: np.ndarray                     # 權重
    mu: np.ndarray
    sd: np.ndarray
    cut: np.ndarray
    cols: np.ndarray                  # 模型的第 j 條軸 = s5_axes_v1.csv（與分數矩陣）的第 cols[j] 欄
    axis_ids: list = field(default_factory=list)


@dataclass
class Frames:
    meta: pd.DataFrame                # article_id、outlet、month、split、row（分數矩陣的列）、topic；index 0..n-1
    S: np.ndarray                     # 分數，篇 x 14
    P: np.ndarray                     # 判斷（0/1）
    L: np.ndarray                     # S4 LLM 標籤 frames_all（0/1）
    model: Model
    scope: str
    source: str                       # 一句話說明


def add_args(ap):
    ap.add_argument("--s6", default=DEFAULT_S6, help=f"S6 資料夾（預設 {DEFAULT_S6}）")
    ap.add_argument("--cook-s6", default=DEFAULT_COOK_S6, help=f"有 cook_coders 與 frame_profiles.csv 的 S6 資料夾（預設 {DEFAULT_COOK_S6}）")
    ap.add_argument("--scope", default="heldout", choices=SCOPES,
                    help="heldout：S6 交付的 valid+test 判斷（預設）；full：ours 全期；prototype：12/6 的原型 pooled")


def axes_table(root):
    return pd.read_csv(Path(root) / "s5/s5_axes_v1.csv", encoding="utf-8-sig")


def load_model(path, root, name=None) -> Model:
    path = Path(path)
    z = np.load(path)
    axes = axes_table(root)
    meta_p = path.with_suffix(".json")
    feats = json.loads(meta_p.read_text(encoding="utf-8")).get("features") if meta_p.exists() else None
    if feats and isinstance(feats, list) and isinstance(feats[0], str) and ":" in feats[0]:
        ids = [f.split(":", 1)[1] for f in feats]
        pos = {a: i for i, a in enumerate(axes["axis_id"])}
        cols = np.array([pos[a] for a in ids])
    else:                                       # 原型：1,023 軸，與 s5_axes_v1.csv 同順序
        cols = np.arange(z["essence"].shape[1])
        ids = axes["axis_id"].tolist()
    return Model(name or path.stem, z["essence"], z["weights"], z["mu"], z["sd"], z["cutoff"], cols, ids)


def _labels(root):
    lab = {}
    with open(Path(root) / "s4/s4_frames_llm_v2.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("frames_all") is not None:
                lab[r["article_id"]] = r["frames_all"]
    return lab


def _topics(root):
    top = {}
    with open(Path(root) / "s3/s3_topics_v1.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            top[r["article_id"]] = r.get("cap_label") if r.get("cap_code") is not None else None
    return top


def _onehot(lists):
    k = {f: i for i, f in enumerate(FRAMES)}
    M = np.zeros((len(lists), len(FRAMES)), dtype=int)
    for i, fs in enumerate(lists):
        for f in fs or []:
            M[i, k[f]] = 1
    return M


def latest_predictions(s6):
    files = sorted(Path(s6).glob("s6_predictions_v*.jsonl"), key=lambda p: int(re.search(r"_v(\d+)", p.name).group(1)))
    if not files:
        raise FileNotFoundError(f"{s6} 裡沒有 s6_predictions_v*.jsonl")
    return files[-1]


def load(root, s6=DEFAULT_S6, scope="heldout") -> Frames:
    root = Path(root)
    rows = pd.read_csv(root / "s5/s5_score_rows_v1.csv", encoding="utf-8-sig")
    lab = _labels(root)
    top = _topics(root)

    if scope == "prototype":
        model = load_model(Path(s6) / "models/pooled.npz", root)
        z = np.load(Path(s6) / "models/pooled.npz")
        S, L = z["train_scores"][COOK_N:], z["train_labels"][COOK_N:].astype(int)
        meta = rows[rows["article_id"].isin(lab)].reset_index(drop=True)
        if len(meta) != len(S):
            raise RuntimeError(f"文章數對不上：score_rows 有標籤 {len(meta)}，pooled {len(S)}")
        P = (S >= model.cut[None, :]).astype(int)
        src = "S6 原型 pooled（out-of-fold，2021-01 到 2026-10）"
    elif scope == "heldout":
        pf = latest_predictions(s6)
        recs = [json.loads(line) for line in open(pf, encoding="utf-8")]
        recs = [r for r in recs if r["article_id"] in lab]
        kind = recs[0]["model_version"].rsplit("-", 1)[0]
        model = load_model(Path(s6) / "models" / f"{kind}.npz", root)
        ids = [r["article_id"] for r in recs]
        S = np.array([[r["scores"][f] for f in FRAMES] for r in recs], dtype=float)
        P = _onehot([r["pred_frames"] for r in recs])
        if not np.array_equal(P, (S >= model.cut[None, :]).astype(int)):
            raise RuntimeError("pred_frames 與分數 >= cutoff 不一致")
        meta = rows.set_index("article_id").loc[ids].reset_index()
        L = _onehot([lab[a] for a in ids])
        src = f"S6 交付 {pf.name}（{recs[0]['model_version']}，valid + test，模型沒學過的文章）"
    elif scope == "full":
        mp = Path(s6) / "models/ours.npz"
        model = load_model(mp, root)
        z = np.load(mp)
        meta = rows[rows["article_id"].isin(lab)].reset_index(drop=True)
        oof = pd.Series(np.arange(len(z["article_ids"])), index=[str(a) for a in z["article_ids"]])
        S = np.full((len(meta), len(FRAMES)), np.nan)
        hit = meta["article_id"].isin(oof.index).to_numpy()
        S[hit] = z["train_scores"][oof.loc[meta.loc[hit, "article_id"]].to_numpy()]
        B = np.load(root / "s5/s5_bias_v1.npy", mmap_mode="r")
        r = meta.loc[~hit, "row"].to_numpy()
        X = (np.asarray(B[r][:, model.cols], dtype=np.float64) - model.mu) / model.sd
        S[~hit] = X @ model.W.T
        P = (S >= model.cut[None, :]).astype(int)
        L = _onehot([lab[a] for a in meta["article_id"]])
        src = (f"S6 ours（{mp.parent.parent.name}，train 用 out-of-fold 分數 {int(hit.sum()):,} 篇、"
               f"valid + test 用模型算 {int((~hit).sum()):,} 篇）")
    else:
        raise ValueError(scope)
    meta = meta.copy()
    meta["topic"] = meta["article_id"].map(top)           # 只用兩模型一致的主題（cap_code 非空）
    return Frames(meta, S, P, L, model, scope, src)

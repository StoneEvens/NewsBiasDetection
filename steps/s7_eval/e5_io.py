"""E5 的讀資料與命令列（方法見 e5_checks.py 與 docs/evaluation/e5_profiles.md）。

在 repo 根目錄執行：

  Plan D 交付檔（<NBD_DATA>/<資料集>/，只用各步驟的公開 load_*；尚未在正式資料上試跑）：
    python -m steps.s7_eval.e5_io --dataset cook --boot 500
    python -m steps.s7_eval.e5_io --dataset news --boot 100
    設定（essence、blend_k、min_articles、min_group_side、軸集合）讀 config.yaml 的 frames 段，
    與 S6 相同；--essence、--axes all 可覆寫。用全部有標籤的文章（與 S6 最終模型相同）。
    結果：<NBD_DATA>/<資料集>/s7/e5/<標籤>/

  2026-12-03 共用資料包（扁平結構，例如複製到 output/），對齊 output/s6/ 的原型：
    python -m steps.s7_eval.e5_io --pack output --dataset cook --axes all --essence today --boot 500
    python -m steps.s7_eval.e5_io --pack output --dataset news --axes all --essence today --n 0 --split all --boot 100
    cook：s4/cook 的 bias、docs、labels（標注者最終標籤），主題用 s3/cap 兩個模型的答案。
    news：s5/s5_bias_v1.npy（mmap）、s5_score_rows_v1.csv、s5_axes_v1.csv、s4/s4_frames_llm_v2.jsonl
          的 frames_all、s3/s3_topics_v1.jsonl；--split 選切分、--n 隨機抽篇數（0 = 全部，seed 42）。
          全量 185,252 篇約需 5GB 記憶體。
    結果：<pack>/e5/<標籤>/

每次輸出三個檔：e5_frames.csv（逐框架）、e5_similarity.csv（框架兩兩）、e5_summary.json（摘要與設定）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.frames import FRAME_NAMES
from steps.s7_eval.e5_checks import ESSENCES, e5, group_matrix, topic_weights

FRAMES = sorted(FRAME_NAMES)        # 與 S6 的框架欄順序相同
REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {"essence": "blend", "blend_k": "estimate", "min_articles": 5, "min_group_side": 3}


def _axis_file_ids(rel):
    return pd.read_csv(REPO / rel, encoding="utf-8-sig")["axis_id"].tolist()


def _select(axis_ids, want):
    pos = {x: j for j, x in enumerate(axis_ids)}
    return np.array([pos[x] for x in want if x in pos], dtype=np.int64)


# ------------------------------------------------------------------------- 共用資料包 ----
def load_pack_cook(pack, axis_file=None):
    root = Path(pack)
    B = np.load(root / "s4/cook/bias.npy")
    axes = pd.read_csv(root / "s4/cook/axes.csv", encoding="utf-8-sig")
    docs = pd.read_csv(root / "s4/cook/docs.csv", encoding="utf-8-sig")
    lab = pd.read_csv(root / "s4/cook/labels.csv", encoding="utf-8-sig").set_index("doc_id").loc[docs["doc_id"]]
    Y = lab[FRAMES].values.astype(int)

    def cap(name):
        out = {}
        with open(root / "s3/cap" / name, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[r["doc_id"]] = int(r["labels"][0]) if r.get("valid") and r.get("labels") else None
        return out
    a, b = cap("labels_gptoss_cook.jsonl"), cap("labels_gemma_cook.jsonl")
    G = group_matrix([topic_weights((a.get(d), b.get(d))) for d in docs["doc_id"]])
    cols = np.arange(len(axes)) if axis_file is None else _select(list(axes["axis_id"]), _axis_file_ids(axis_file))
    return np.asarray(B[:, cols], dtype=np.float64), Y, G


def load_pack_news(pack, axis_file=None, n=10916, split="train", seed=42):
    from common.models import topic_codes
    root = Path(pack)
    rows = pd.read_csv(root / "s5/s5_score_rows_v1.csv", encoding="utf-8-sig")
    axes = pd.read_csv(root / "s5/s5_axes_v1.csv", encoding="utf-8-sig")
    labels = {}
    with open(root / "s4/s4_frames_llm_v2.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("frames_all") is not None:
                labels[r["article_id"]] = r["frames_all"]
    keep = rows[rows["article_id"].isin(labels)]
    if split != "all":
        keep = keep[keep["split"] == split]
    if n and n < len(keep):
        keep = keep.sample(n=n, random_state=seed)
    keep = keep.sort_values("row")
    ids = keep["article_id"].tolist()
    want, topics = set(ids), {}
    with open(root / "s3/s3_topics_v1.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["article_id"] in want:
                topics[r["article_id"]] = topic_weights(topic_codes(r))
    G = group_matrix([topics.get(a, {}) for a in ids])
    Y = np.array([[f in labels[a] for f in FRAMES] for a in ids], dtype=int)
    cols = np.arange(len(axes)) if axis_file is None else _select(list(axes["axis_id"]), _axis_file_ids(axis_file))
    B = np.load(root / "s5/s5_bias_v1.npy", mmap_mode="r")
    X = np.asarray(B[keep["row"].to_numpy()][:, cols], dtype=np.float64)
    print(f"news（資料包）：{len(labels)} 篇有標籤，split={split}，取 {len(ids)} 篇")
    return X, Y, G


# --------------------------------------------------------------------- Plan D 交付檔 ----
def load_delivered(dataset, axis_file=None):
    """只用各步驟公開的 load_*（S5 分數、S4 標籤、S3 主題）。"""
    from common.models import topic_codes
    from steps.s3_topics import load_topics
    from steps.s4_frames import load_frames_llm, load_gold
    from steps.s5_microframe import load_scores
    if dataset == "cook":
        labels = {r["article_id"]: r["final_frames"] for r in load_gold(dataset=dataset)}
    else:
        labels = {r["article_id"]: r["frames_all"] for r in load_frames_llm(dataset=dataset)}
    sc = load_scores(feature="bias", dataset=dataset)
    keep = [i for i, a in enumerate(sc["article_ids"]) if a in labels]
    ids = [sc["article_ids"][i] for i in keep]
    cols = np.arange(len(sc["axis_ids"])) if axis_file is None else _select(sc["axis_ids"], _axis_file_ids(axis_file))
    X = np.asarray(sc["bias"][keep][:, cols], dtype=np.float64)
    Y = np.array([[f in labels[a] for f in FRAMES] for a in ids], dtype=int)
    try:
        top = {r["article_id"]: r for r in load_topics(dataset=dataset)}
    except FileNotFoundError:
        top = {}
    G = group_matrix([topic_weights(topic_codes(top[a])) if a in top else {} for a in ids])
    return X, Y, G


# ----------------------------------------------------------------------------- 命令列 ----
def write_outputs(out, rows, pairs, summary):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out / "e5_frames.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).round(4).to_csv(out / "e5_similarity.csv", index=False, encoding="utf-8-sig")
    (out / "e5_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float),
                                         encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="news", choices=["news", "cook"])
    ap.add_argument("--pack", help="共用資料包資料夾（扁平結構）；不給時讀 Plan D 交付檔")
    ap.add_argument("--axes", default="design", choices=["design", "all"],
                    help="design：cook 用設計 A、news 用設計 B 的軸檔（config frames.axis_sets）；all：全部軸")
    ap.add_argument("--essence", choices=ESSENCES, help="覆寫 config 的 frames.essence")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--halves", type=int, default=20)
    ap.add_argument("--n", type=int, default=10916, help="--pack news：抽樣篇數，0 = 全部")
    ap.add_argument("--split", default="train", choices=["train", "valid", "test", "all"], help="--pack news")
    ap.add_argument("--out", help="輸出資料夾")
    a = ap.parse_args(argv)

    from common.config import load_config
    cfg = load_config(dataset=a.dataset)
    f = cfg.get("frames") or {}
    s = {k: f.get(k, v) for k, v in DEFAULTS.items()}
    if a.essence:
        s["essence"] = a.essence
    if s["blend_k"] != "estimate":
        s["blend_k"] = float(s["blend_k"])
    design = "A" if a.dataset == "cook" else "B"
    axis_file = None if a.axes == "all" else (f.get("axis_sets") or {}).get(design)
    seed = int(f.get("seed", 42))

    if a.pack:
        if a.dataset == "cook":
            X, Y, G = load_pack_cook(a.pack, axis_file)
        else:
            X, Y, G = load_pack_news(a.pack, axis_file, a.n, a.split, seed)
    else:
        X, Y, G = load_delivered(a.dataset, axis_file)
    print(f"{a.dataset}：{X.shape[0]} 篇、{X.shape[1]} 軸、{Y.shape[1]} 框架；essence={s['essence']}")
    rows, pairs, summary = e5(X, Y, G, FRAMES, s, n_boot=a.boot, n_halves=a.halves,
                              top_k=int(f.get("top_k", 10)), seed=seed)
    summary["source"] = {"pack": a.pack, "dataset": a.dataset, "axes": a.axes, "axis_file": axis_file,
                         "split": a.split if a.pack and a.dataset == "news" else "all labelled",
                         "n": a.n if a.pack and a.dataset == "news" else None}

    if a.out:
        out = Path(a.out)
    else:
        tag = f"{a.dataset}_{design if a.axes == 'design' else 'all'}_{s['essence']}"
        if a.pack and a.dataset == "news":
            tag += f"_{a.split}_{'full' if a.n == 0 else a.n}"
        if a.pack:
            out = Path(a.pack) / "e5" / tag
        else:
            from common.paths import data_root
            out = data_root(a.dataset) / "s7" / "e5" / tag
    write_outputs(out, rows, pairs, summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    print(f"已寫入 {out}")


if __name__ == "__main__":
    sys.exit(main())

"""單篇 API 在 ours_context 下的參考分布（彥勳，2026-12-17）。

ours_context 的文章讀法（字詞權重與修飾詞）只能透過 S6 公開介面 predict(tokens=...) 一篇一篇算，
每篇約 1 秒，所以參考分布另外用這支程式平行算好，存在 article_api 會讀的快取：
<NBD_DATA>/s8/yanxun/reference/ours_context.npz（stance、intensity、labels、cap，與 pooled 版同樣的欄位）。

參考文章 = 模型留下的 20% 訓練文章（npz 的 held_ids，25,783 篇）中隨機抽 2,000 篇（seed 42）；
框架分數的百分位仍用全部 held_scores。
每篇的 z 由 predict() 的逐軸貢獻還原（與 article_api._context_scores 相同），再算 stance 與 intensity。

    python -m steps.s8_analysis.yanxun.context_reference --s6 output/s6_no_topic --context-data <Plan D 版面> --workers 10

--context-data 底下要有 news/s2/s2_articles_v*.jsonl（tokens）、news/s5 詞層級檔、news/s6/models/ours_context.*。
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common.paths import base_root

_W = {}


def _init(context_data, names, frames, weights, threads):
    os.environ["NBD_DATA"] = str(context_data)
    import torch
    torch.set_num_threads(threads)
    _W.update(names=names, frames=frames, W=weights)


def _z_of(item):
    from steps.s6_frame_model import predict
    aid, tokens = item
    r = predict(tokens=tokens, model="ours_context", dataset="news")
    names, frames, W = _W["names"], _W["frames"], _W["W"]
    C = np.array([[r["contribution"][f][n] for n in names] if f in r["contribution"] else np.zeros(len(names))
                  for f in frames])
    z = (C * W).sum(0) / np.maximum((W ** 2).sum(0), 1e-300)
    return aid, z.astype(np.float32)


def main(argv=None):
    from steps.s8_analysis.yanxun.article_api import ArticleAnalyzer, _find
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--s6", required=True)
    p.add_argument("--context-data", required=True)
    p.add_argument("--root", help="預設 NBD_DATA")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=2, help="每個 worker 的 torch 執行緒")
    p.add_argument("--limit", type=int, help="只算前幾篇（測試用，不寫快取）")
    p.add_argument("--sample", type=int, default=2000,
                   help="從留下的文章隨機抽幾篇（seed 42；0 = 全部）。predict() 每篇約 1 秒、平行也快不多，全部要 7 小時以上")
    a = p.parse_args(argv)
    root = Path(a.root) if a.root else base_root()
    an = ArticleAnalyzer("ours_context", root=root, s6_dir=a.s6, context_data=a.context_data)
    m = np.load(Path(a.s6) / "models" / "ours_context.npz")
    held_all = m["held_ids"].tolist()
    pos = np.arange(len(held_all))
    if a.sample and a.sample < len(held_all):
        pos = np.sort(np.random.default_rng(42).choice(len(held_all), a.sample, replace=False))
    if a.limit:
        pos = pos[:a.limit]
    held = [held_all[i] for i in pos]
    want = set(held)
    s2 = sorted((Path(a.context_data) / "news" / "s2").glob("s2_articles_v*.jsonl"))[-1]
    toks = {}
    with open(s2, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["article_id"] in want:
                toks[r["article_id"]] = r["tokens"]
    missing = want - set(toks)
    if missing:
        raise SystemExit(f"S2 裡找不到 {len(missing)} 篇留下的訓練文章")
    names = [f"bias:{x}" for x in an.feat_axes]
    Z = {}
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(a.context_data, names, an.frames, an.weights, a.threads)) as ex:
        for i, (aid, z) in enumerate(ex.map(_z_of, ((h, toks[h]) for h in held), chunksize=16)):
            Z[aid] = z
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(held)}", flush=True)
    Zm = np.stack([Z[h] for h in held]).astype(np.float64)
    n = len(held)
    labels = an.train_labels[pos]
    check = np.abs(Zm @ an.weights.T - m["held_scores"][pos])
    check = check[np.isfinite(check)]
    print("分數與 held_scores 的最大差", float(check.max()))
    cap = np.full(n, -1, dtype=np.int16)
    names_cap = {}
    tp = _find(root, "s3", "s3_topics_v1.jsonl")
    if tp:
        code = {}
        with open(tp, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("cap_code") is not None:
                    code[r["article_id"]] = int(r["cap_code"])
                    names_cap[int(r["cap_code"])] = r.get("cap_label") or ""
        cap[:] = [code.get(h, -1) for h in held]
    codes = sorted(names_cap)
    ref = {"stance": an.stance_of(Zm).astype(np.float32), "intensity": an.intensity_of(Zm).astype(np.float32),
           "labels": labels.copy(), "cap": cap, "n_cook": np.array(0), "article_ids": np.array(held, dtype=str),
           "cap_codes": np.array(codes, dtype=np.int16), "cap_names": np.array([names_cap[c] for c in codes], dtype=str),
           "positions": pos, "fingerprint": np.array(an._ref_fingerprint())}
    if a.limit:
        print("--limit：不寫快取")
        return
    out = root / "s8" / "yanxun" / "reference" / "ours_context.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **ref)
    print("寫入", out, n, "篇")


if __name__ == "__main__":
    main()

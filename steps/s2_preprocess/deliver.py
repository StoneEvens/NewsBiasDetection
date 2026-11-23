"""S2 交付檔：把清理與斷詞的結果寫成協作規範的 s2_articles_v<版本>.jsonl。

    python -m steps.s2_preprocess.run deliver

讀 output/s2/clean/ 與 output/s2/segment/，加上：
- article_id：媒體代碼_網址 SHA-1 前 10 碼（協作規範；之後所有步驟靠它對回文章）。
  管線內部的檔案仍用 doc_id（網址），兩者可用 article_id() 互換。
- camp、medium：resources/outlets.tsv（medium 待 S2 負責人確認）。
- dup_group：清理後全文（去掉空白）完全相同的文章同一組，只出現一次的為 null。
- 清理後全文或斷詞為空的文章不放進交付檔（契約不允許），篇數寫進說明檔。
- split：train/valid/test = 70/15/15，以 dup_group 為單位、依 outlet × month 分層，seed 42。
  這是交接時的暫定規則（見 Plan R「Handed off」與 worklog）；S6 目前不讀這一欄。
契約檢查沒過就不寫檔；檔案已存在時不覆蓋（內容有改請升 preprocess.deliver_version）。
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common.config import log, read_jsonl_gz
from common.contracts import validate
from common.io import write_jsonl, write_sidecar
from common.paths import data_path

SEED = 42
RATIOS = (("train", 0.70), ("valid", 0.15), ("test", 0.15))
HERE = Path(__file__).resolve().parent


def article_id(outlet: str, url: str) -> str:
    """媒體代碼_網址 SHA-1 前 10 碼，例如 ltn_3f2a9c01be。"""
    return f"{outlet}_{hashlib.sha1(url.encode('utf-8')).hexdigest()[:10]}"


def dup_groups(texts: dict[str, str]) -> dict[str, str | None]:
    """doc_id -> dup_group（全文去空白後相同者同組，組名 dup_0001 起）。"""
    by = defaultdict(list)
    for d, t in texts.items():
        by[re.sub(r"\s+", "", t or "")].append(d)
    out, n = {d: None for d in texts}, 0
    for key in sorted(by, key=lambda k: min(by[k])):
        if len(by[key]) > 1 and key:
            n += 1
            for d in by[key]:
                out[d] = f"dup_{n:04d}"
    return out


def assign_split(units: list[tuple[str, str]], seed: int = SEED) -> dict[str, str]:
    """units: (單位 id, 分層鍵)。每層打亂後依比例切，單位內所有文章同一個 split。"""
    rng = random.Random(seed)
    layers = defaultdict(list)
    for u, layer in sorted(units):
        layers[layer].append(u)
    out = {}
    for layer in sorted(layers):
        us = layers[layer]
        rng.shuffle(us)
        n, start = len(us), 0
        for i, (name, r) in enumerate(RATIOS):
            end = n if i == len(RATIOS) - 1 else start + round(n * r)
            for u in us[start:end]:
                out[u] = name
            start = end
    return out


def build(cfg) -> list[dict]:
    clean = {a["doc_id"]: a for a in read_jsonl_gz(cfg.step_dir("clean") / "articles.jsonl.gz")}
    tokens = {a["doc_id"]: a["tokens"] for a in read_jsonl_gz(cfg.step_dir("segment") / "articles.jsonl.gz")}
    pre = cfg.get("preprocess") or {}
    o = pd.read_csv(cfg.path(pre.get("outlets_file", HERE / "resources" / "outlets.tsv")), sep="\t",
                    comment="#").set_index("outlet")
    ids = [d for d in clean if d in tokens and (clean[d].get("text") or "").strip() and tokens[d]]
    build.dropped = len(clean) - len(ids)
    dup = dup_groups({d: clean[d]["text"] for d in ids})
    unit = {d: dup[d] or d for d in ids}
    first = {}
    for d in ids:
        first.setdefault(unit[d], d)
    split = assign_split([(u, f"{clean[d]['outlet']}|{clean[d].get('month')}") for u, d in first.items()],
                         int(pre.get("seed", SEED)))
    rows = []
    for d in ids:
        a = clean[d]
        rows.append({
            "article_id": article_id(a["outlet"], d), "url": d, "outlet": a["outlet"],
            "camp": str(o.at[a["outlet"], "camp"]), "medium": str(o.at[a["outlet"], "medium"]),
            "pub_day": str(a.get("pub_day") or ""), "month": str(a.get("month") or ""),
            "section_raw": a.get("section") or None, "title": a.get("title") or "",
            "text": a.get("text") or "", "n_chars": len(a.get("text") or ""),
            "tokens": tokens[d], "dup_group": dup[d], "split": split[unit[d]]})
    return rows


def run_deliver(cfg):
    version = int((cfg.get("preprocess") or {}).get("deliver_version", 1))
    rows = build(cfg)
    errs = validate("s2_articles", rows)
    if errs:
        raise RuntimeError("契約檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))
    out = data_path("s2", "articles", version)
    n = write_jsonl(out, rows)
    write_sidecar(out, params={"deliver_version": version, "seed": SEED, "ratios": "70/15/15",
                               "split_unit": "dup_group", "strata": "outlet x month"},
                  n_rows=n, checks=['common.contracts.validate("s2_articles") 全部通過'],
                  known_issues=[f"清理後全文或斷詞為空、未放進交付檔：{build.dropped} 篇",
                                "medium 為暫定對照（resources/outlets.tsv），待 S2 負責人確認",
                                "split 為交接時的暫定規則，待 S2 負責人定案"])
    log.info("Wrote %d articles to %s", n, out)
    return out

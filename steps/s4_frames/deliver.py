"""S4 交付檔：s4_frames_llm_v<版本>.jsonl（D-022），由 llm_labels 的投票結果組成。

    python -m steps.s4_frames.run deliver

讀 output/<資料集>/s4/llm_labels/vote.csv（每篇每個框架：投票判定 0/1 與各模型的平均強度）
與最新的 s2_articles（網址 -> article_id），每篇一列：
- frames：投票判定使用的框架中，平均強度最高的至多 3 個（框架名稱，common.frames.FRAME_NAMES；
  強度相同時依 FRAME_KEYS 的順序）。
- frames_all：投票判定使用的全部框架，依平均強度由高到低。
- votes：每個投票模型的原始輸出，14 個框架各自的強度（0 沒有、1 順帶提及、2 明確使用、3 核心），
  例如 {"qwen": {"Economic": 2, ...}, "gemma": {...}}（v2 起，D-022）。模型的鍵是 config 的
  cap.models[].key（S4 用 S3 的兩個模型投票，D-021、D-024；取代依名稱猜的 gpt / gemma；讀取用 common.models）。
- agreement：尚未定義，暫為 null（D-022）。
任一模型沒有答案的文章（投票為空）不放進交付檔，篇數寫進說明檔。
資料集 cook 另寫 s4_gold_v<llm_labels.gold_version>.jsonl：Cook et al. 兩位標注者各一列（coder_1、coder_2），
final_frames 為資料集的最終標籤（Plan D）。
契約檢查沒過就不寫檔；檔案已存在時不覆蓋（內容有改請升 llm_labels.deliver_version）。
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from common.config import log
from common.contracts import validate
from common.frames import FRAME_NAMES, MAX_FRAMES_PER_ARTICLE
from common.io import write_jsonl, write_sidecar
from common.models import config_keys
from common.paths import data_path


def voting_models(cfg) -> dict[str, str]:
    """{model name as in labels.csv: model key} for the two voting models, S3's cap.models
    (D-021, D-024)."""
    keys = config_keys(cfg.get("cap") or {}, "cap")
    return {m["model"]: k for m, k in zip((cfg.get("cap") or {})["models"], keys)}


def read_strengths(path, key_of: dict[str, str]) -> dict[str, dict[str, dict[str, int]]]:
    """labels.csv -> doc_id -> {模型鍵: {框架: 強度}}，只取投票的模型（key_of：模型名稱 -> 鍵）。"""
    lab = pd.read_csv(path, encoding="utf-8-sig")
    lab = lab[lab["model"].isin(key_of)]
    out: dict[str, dict] = {}
    for r in lab.itertuples(index=False):
        d = r._asdict()
        if any(pd.isna(d[f]) for f in FRAME_NAMES):
            continue
        out.setdefault(d["doc_id"], {})[key_of[d["model"]]] = {f: int(d[f]) for f in FRAME_NAMES}
    return out


def build_rows(vote: pd.DataFrame, id_of: dict[str, str], strengths=None) -> tuple[list[dict], int]:
    """vote: vote.csv（doc_id、每個框架的 0/1、mean_<框架>）；strengths: read_strengths() 的結果
    （None = votes 為 null）。回傳 (rows, 沒有投票的篇數)。"""
    order = {f: i for i, f in enumerate(FRAME_NAMES)}
    present = vote[list(FRAME_NAMES)].to_numpy(dtype=float)
    mean = vote[[f"mean_{f}" for f in FRAME_NAMES]].to_numpy(dtype=float)
    ok = ~np.isnan(present).any(axis=1)
    rows = []
    for i in np.flatnonzero(ok):
        used = [f for j, f in enumerate(FRAME_NAMES) if present[i, j] == 1]
        used.sort(key=lambda f: (-mean[i, order[f]], order[f]))
        d = vote["doc_id"].iat[i]
        rows.append({"article_id": id_of[d], "frames": used[:MAX_FRAMES_PER_ARTICLE], "frames_all": used,
                     "votes": strengths.get(d) if strengths is not None else None, "agreement": None})
    return rows, int((~ok).sum())


def gold_rows(dataset_file, s2_rows, codes=FRAME_NAMES) -> list[dict]:
    """Cook et al.'s coders as s4_gold (cook dataset, Plan D): two rows per article (annotator
    coder_1, coder_2) with that coder's frames, and final_frames = the dataset's final labels."""
    ds = pd.read_csv(dataset_file, dtype=str, keep_default_na=False).drop_duplicates("web_link").set_index("web_link")
    split = lambda v: [f.strip() for f in str(v).split(",") if f.strip()]   # noqa: E731
    rows = []
    for a in s2_rows:
        r = ds.loc[a["url"]]
        final = split(r["frames"])
        for who, col in (("coder_1", "annotator_1"), ("coder_2", "annotator_2")):
            rows.append({"article_id": a["article_id"], "annotator": who, "frames": split(r[col]),
                         "final_frames": final})
    unknown = {f for r in rows for f in r["frames"] + r["final_frames"]} - set(codes)
    if unknown:
        raise ValueError(f"unknown frame names in {dataset_file}: {sorted(unknown)}")
    return rows


def run_gold(cfg, s2_rows):
    lcfg = cfg.get("llm_labels") or {}
    version = int(lcfg.get("gold_version", 1))
    dataset_file = cfg.path(lcfg.get("dataset_file", "steps/s4_frames/resources/framing/chinese_news_framing_dataset.csv"))
    rows = gold_rows(dataset_file, s2_rows)
    errs = validate("s4_gold", rows)
    if errs:
        raise RuntimeError("契約檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))
    out = data_path("s4", "gold", version)
    n = write_jsonl(out, rows)
    agree = sum(r["frames"] == r["final_frames"] for r in rows)
    write_sidecar(out, params={"version": version, "source": str(dataset_file),
                               "annotators": "coder_1 = annotator_1, coder_2 = annotator_2 (Cook et al. 2025)",
                               "final_frames": "the dataset's frames column (final labels)"},
                  n_rows=n, checks=['common.contracts.validate("s4_gold") 全部通過'],
                  known_issues=[f"文章 {n // 2} 篇；與 final_frames 完全相同的標注 {agree} 列"])
    log.info("Wrote %d rows (%d articles) to %s", n, n // 2, out)
    return out


def run_deliver(cfg):
    from steps.s2_preprocess import load_articles

    lcfg = cfg.get("llm_labels") or {}
    version = int(lcfg.get("deliver_version", 1))
    s2 = load_articles()
    if cfg.dataset == "cook":                     # Cook's coders as s4_gold (Plan D)
        run_gold(cfg, s2)
    vfile = cfg.step_dir("llm_labels") / "vote.csv"
    if not vfile.exists():
        raise RuntimeError(f"{vfile} is missing: run llm_labels (and, for a new pair of models, "
                           "tools/cutoffs/fit_cutoffs.py) first")
    vote = pd.read_csv(vfile, encoding="utf-8-sig")
    id_of = {a["url"]: a["article_id"] for a in s2}
    missing = set(vote["doc_id"]) - set(id_of)
    if missing:
        raise RuntimeError(f"{len(missing)} articles of vote.csv are not in s2_articles (e.g. {sorted(missing)[:2]})")
    key_of = voting_models(cfg)
    voters = {k: m for m, k in key_of.items()}
    strengths = read_strengths(cfg.step_dir("llm_labels") / "labels.csv", key_of)
    rows, no_vote = build_rows(vote, id_of, strengths)
    keys = sorted(voters)
    bad = [r["article_id"] for r in rows if not r["votes"] or sorted(r["votes"]) != keys]
    if bad:
        raise RuntimeError(f"{len(bad)} articles lack a strength from every voting model (e.g. {bad[:2]})")
    errs = validate("s4_frames_llm", rows)
    if errs:
        raise RuntimeError("契約檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))
    out = data_path("s4", "frames_llm", version)
    n = write_jsonl(out, rows)
    n_all = Counter(len(r["frames_all"]) for r in rows)
    share = Counter(f for r in rows for f in r["frames_all"])
    write_sidecar(out, params={"version": version, "dataset": cfg.dataset, "source": "s4/llm_labels/vote.csv",
                               "frames": f"top {MAX_FRAMES_PER_ARTICLE} by mean strength (names)",
                               "frames_all": "every frame the vote marks present",
                               "votes": "each voting model's strength (0-3) for all 14 frames",
                               "model_keys": voters,
                               "agreement": "null (undefined)"},
                  n_rows=n, checks=['common.contracts.validate("s4_frames_llm") 全部通過'],
                  known_issues=[f"任一模型沒有答案、未放進交付檔：{no_vote} 篇",
                                f"frames_all 超過 {MAX_FRAMES_PER_ARTICLE} 個框架的文章：{sum(v for k, v in n_all.items() if k > MAX_FRAMES_PER_ARTICLE)} 篇；沒有框架的文章：{n_all[0]} 篇",
                                "各框架篇數（frames_all）：" + "、".join(f"{k} {v}" for k, v in share.most_common())])
    log.info("Wrote %d rows to %s (%d without a vote left out)", n, out, no_vote)
    return out

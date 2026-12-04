"""S5 交付檔（D-023，提議）：語意軸定義與文章 microframe 分數。

    python -m steps.s5_microframe.run deliver

讀 output/<dataset>/s5/score/（run_score 的結果）與最新的 s2_articles（網址 -> article_id、split），寫：

s5_axes_v<版本>.csv          語意軸定義（小表，CSV），一條軸一列，順序即分數矩陣的欄順序：
    axis_id      依賴鍵，沿用軸檔的文字 ID（例如 戒嚴|解嚴），定案後不重編
    pole_neg     軸的負端詞（軸檔的 left；同義詞以 / 分隔）
    pole_pos     軸的正端詞（軸檔的 right）；bias 為正 = 文章用詞偏向 pole_pos
    source       moe_antonyms（教育部反義詞候選）、frameaxis_wordnet（FrameAxis 的 WordNet 反義詞中譯，
                 舊的 168 條）或兩者（以 ; 分隔）
    included     是否納入後續計算；只列實際計分的軸，所以全部為 true
    label_neg、label_pos   選填的可讀名稱（軸檔的 label_left、label_right）
    in_frame_set  屬於 S6 設計 A 的暫定框架集（axes_zh_frame_provisional.csv）
    in_top1000    屬於 S6 設計 B 的 top 1,000（axes_zh_top1000.csv）
    axes_version  語意軸表版本（軸檔名稱與 MD5 前 8 碼，例如 axes_zh_v2-eaddb39a）
s5_bias_v<版本>.npy、s5_intensity_v<版本>.npy
                             文章 × 軸的分數矩陣（float32；計算用 float64）。列順序同 s5_score_rows，
                             欄順序同 s5_axes。可用 numpy.load(..., mmap_mode="r") 只讀需要的部分。
s5_vocabulary_v<版本>.txt   詞彙（UTF-8，一行一詞），順序即 s5_word_scores 的列順序（Plan C）
s5_word_scores_v<版本>.npy  詞 × 軸的分數 s(w, a)（float32），欄順序同 s5_axes；S6 用來找推動每條軸的詞
                             （文章的詞數由 s2_articles 的 tokens 與詞彙重建）
s5_score_rows_v<版本>.csv    列索引：row（從 0 起）、article_id、outlet、month、split。
                             詞彙太少（少於 vocabulary.min_words_per_article）或沒有正文的文章沒有分數。
文章分數的概念是 article_id × axis_id × feature（bias 或 intensity）→ value；
公開介面 load_scores() 依這個格式讀取。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import log
from common.contracts import validate
from common.io import write_sidecar
from common.paths import data_path

HERE = Path(__file__).resolve().parent
AXES_DIR = HERE / "resources" / "axes"


def file_md5(path: Path) -> str:
    """MD5 of the file with line endings as LF, so a Windows checkout (CRLF, git autocrlf) gives
    the same version as Linux."""
    return hashlib.md5(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def axes_version(axis_file: Path) -> str:
    return f"{axis_file.stem}-{file_md5(axis_file)[:8]}"


def axis_sources(axes: pd.DataFrame, wordnet: pd.DataFrame, moe_pairs: set[frozenset]) -> list[str]:
    """Where each axis comes from: any pole-word pair in the MOE candidates, and/or one of the old
    168 WordNet-translation axes (same axis_id or same first pole words)."""
    old_ids = set(wordnet["axis_id"])
    old_pairs = {frozenset((l.split("/")[0], r.split("/")[0])) for l, r in zip(wordnet["left"], wordnet["right"])}
    out = []
    for r in axes.itertuples():
        pairs = {frozenset((a, b)) for a in r.left.split("/") for b in r.right.split("/")}
        src = (["moe_antonyms"] if pairs & moe_pairs else []) + \
              (["frameaxis_wordnet"] if r.axis_id in old_ids or pairs & old_pairs else [])
        out.append(";".join(src) or "unknown")
    return out


def build_axes(axes: pd.DataFrame, version: str, wordnet: pd.DataFrame, moe_pairs: set[frozenset],
               frame_ids: set[str], top_ids: set[str]) -> list[dict]:
    src = axis_sources(axes, wordnet, moe_pairs)
    return [{"axis_id": r.axis_id, "pole_neg": r.left, "pole_pos": r.right, "source": s, "included": True,
             "label_neg": getattr(r, "label_left", "") or None, "label_pos": getattr(r, "label_right", "") or None,
             "in_frame_set": r.axis_id in frame_ids, "in_top1000": r.axis_id in top_ids, "axes_version": version}
            for r, s in zip(axes.itertuples(), src)]


def run_deliver(cfg):
    from steps.s2_preprocess import load_articles

    score = cfg.step_dir("score")
    info = json.loads((score / "info.json").read_text(encoding="utf-8"))
    axis_file = cfg.path(str(info["axis_file"]).replace("\\", "/"))   # written on Windows: backslashes
    version_s = axes_version(axis_file)
    if info.get("axis_file_md5") and not version_s.endswith(info["axis_file_md5"][:8]):
        raise RuntimeError(f"{axis_file} changed after the scores were computed; rerun 'python run.py score'")
    axes = pd.read_csv(score / "axes.csv", dtype=str, encoding="utf-8-sig").fillna("")
    docs = pd.read_csv(score / "docs.csv", encoding="utf-8-sig")
    B = np.load(score / "bias.npy", mmap_mode="r")
    I = np.load(score / "intensity.npy", mmap_mode="r")
    if B.shape != (len(docs), len(axes)) or I.shape != B.shape:
        raise RuntimeError(f"score matrices {B.shape} do not match docs.csv x axes.csv ({len(docs)} x {len(axes)})")

    read = lambda n: pd.read_csv(AXES_DIR / n, dtype=str, encoding="utf-8-sig").fillna("")
    moe = pd.read_excel(AXES_DIR / "candidates" / "candidates_zh_tw.xlsx", sheet_name="moe_axes_deduplicated",
                        dtype=str).fillna("")
    rows_axes = build_axes(axes, version_s, read("axes_zh.csv"),
                           {frozenset((a.strip(), b.strip())) for a, b in zip(moe["word_1"], moe["word_2"])},
                           set(read("axes_zh_frame_provisional.csv")["axis_id"]),
                           set(read("axes_zh_top1000.csv")["axis_id"]))
    errs = validate("s5_axes", rows_axes)
    s2 = {a["url"]: a for a in load_articles()}
    missing = [d for d in docs["doc_id"] if d not in s2]
    if missing:
        errs.append(f"{len(missing)} scored articles are not in s2_articles (e.g. {missing[:2]})")
    if errs:
        raise RuntimeError("交付前檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))

    version = int((cfg.get("axes") or {}).get("deliver_version", 1))
    p_axes = data_path("s5", "axes", version, "csv")
    p_bias, p_int = data_path("s5", "bias", version, "npy"), data_path("s5", "intensity", version, "npy")
    p_rows = data_path("s5", "score_rows", version, "csv")
    p_vocab, p_words = data_path("s5", "vocabulary", version, "txt"), data_path("s5", "word_scores", version, "npy")
    vocab = (cfg.step_dir("embed") / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    Sw = np.load(score / "word_scores.npy", mmap_mode="r")
    if Sw.shape != (len(vocab), len(axes)):
        raise RuntimeError(f"word_scores.npy {Sw.shape} does not match vocabulary x axes ({len(vocab)} x {len(axes)}); "
                           "rerun 'python run.py score'")
    for p in (p_axes, p_bias, p_int, p_rows, p_vocab, p_words):
        if p.exists():
            raise FileExistsError(f"{p} exists; raise axes.deliver_version instead of overwriting")
    p_axes.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_axes).to_csv(p_axes, index=False, encoding="utf-8")
    np.save(p_bias, np.asarray(B, dtype=np.float32))
    np.save(p_int, np.asarray(I, dtype=np.float32))
    pd.DataFrame({"row": range(len(docs)), "article_id": [s2[d]["article_id"] for d in docs["doc_id"]],
                  "outlet": docs["outlet"], "month": docs["month"],
                  "split": [s2[d]["split"] for d in docs["doc_id"]]}).to_csv(p_rows, index=False, encoding="utf-8")
    p_vocab.write_text("".join(w + "\n" for w in vocab), encoding="utf-8")
    np.save(p_words, np.asarray(Sw, dtype=np.float32))

    n_s2 = len(s2)
    common = {"axes_version": version_s, "embedding_model": info.get("embedding_model"),
              "embedding_dtype": info.get("embedding_dtype"), "vocabulary": info.get("vocabulary"),
              "storage": "float32 (computed in float64)", "range": "all scored s2_articles (in_scope all true)"}
    write_sidecar(p_axes, params=common, n_rows=len(rows_axes),
                  checks=['common.contracts.validate("s5_axes") 全部通過'],
                  known_issues=["只列實際計分的軸，included 全部為 true（被篩掉的候選軸未列）",
                                "source：" + "、".join(f"{k} {v}" for k, v in
                                                       pd.Series([r["source"] for r in rows_axes]).value_counts().items())])
    for p, feat in ((p_bias, "bias"), (p_int, "intensity"), (p_rows, None)):
        write_sidecar(p, params={**common, "feature": feat or "row index (article_id)",
                                 "files": [p_bias.name, p_int.name, p_rows.name, p_axes.name],
                                 "rows": "s5_score_rows (article_id)", "columns": "s5_axes (axis_id)"},
                      n_rows=len(docs), checks=["矩陣大小與列、欄索引一致", "所有計分文章都在 s2_articles"],
                      known_issues=[f"s2_articles {n_s2} 篇中 {n_s2 - len(docs)} 篇沒有分數（詞彙太少或沒有正文）"])
    for p, what in ((p_vocab, "vocabulary (one word per line; rows of s5_word_scores)"),
                    (p_words, "word x axis scores s(w, a); rows s5_vocabulary, columns s5_axes")):
        write_sidecar(p, params={**common, "content": what, "files": [p_vocab.name, p_words.name, p_axes.name]},
                      n_rows=len(vocab), checks=["詞彙數與 word_scores 列數一致，word_scores 欄數與 s5_axes 一致"])
    log.info("Wrote S5 deliverable v%d (%s): %d axes, %d articles, %d words", version, version_s, len(rows_axes),
             len(docs), len(vocab))
    return p_axes, p_bias, p_int, p_rows, p_vocab, p_words

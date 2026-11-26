"""S7 的 E4 交付檔 adapter，暫接 D-009 矩陣格式，不呼叫 S5 內部模組。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from common.paths import data_root


def _csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _ids(path):
    return [r.get("doc_id", r.get("article_id")) for r in _csv(path)]


def load_inputs(score_dir=None, expected_docs=None):
    folder = Path(score_dir) if score_dir is not None else data_root() / "s5" / "score"
    files = [folder / name for name in ("docs.csv", "axes.csv", "info.json", "bias.npy")]
    ids, raw_axes = _ids(files[0]), _csv(files[1])
    info = json.loads(files[2].read_text(encoding="utf-8-sig"))
    axes = [{"axis_id": row["axis_id"], "pole_neg": row["left"], "pole_pos": row["right"],
             "source": info["axis_file"], "included": True} for row in raw_axes]
    if info.get("axes") != len(axes) or info.get("articles", len(ids)) != len(ids):
        raise ValueError("S5 info.json 的文章數或軸數與索引不一致")
    expected = None
    if expected_docs is not None:
        expected = _ids(expected_docs)
        files.append(Path(expected_docs))
    scores = {"values": np.load(files[3], allow_pickle=False),
              "article_ids": ids, "expected_article_ids": expected,
              "source_files": files, "info": info}
    return axes, scores, None


def source_hashes(files):
    result = {}
    for file in files:
        digest = hashlib.sha256()
        with Path(file).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        result[str(Path(file).resolve())] = digest.hexdigest()
    return result

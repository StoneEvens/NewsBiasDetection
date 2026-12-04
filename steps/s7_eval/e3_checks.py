"""E3 nominal agreement for two independent sets of frame strengths."""
import csv
import json
from collections import defaultdict

from common.frames import FRAME_NAMES
from common.models import N_MODELS

PRESENT_AT = 2


def read_frame_votes(path):
    """Read S4 JSONL, or pair the upstream labels_ours.csv by doc_id and model."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".csv":
            yield from _read_strength_csv(csv.DictReader(source))
            return
        for line_no, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"第 {line_no} 行 JSON 格式錯誤：{exc}") from exc


def _read_strength_csv(reader):
    required = {"doc_id", "model", *FRAME_NAMES}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("S4 強度 CSV 必須包含 doc_id、model 和 14 個框架")
    articles = defaultdict(dict)
    models = set()
    for row in reader:
        article, model = row["doc_id"], row["model"]
        if not article or not model or model in articles[article]:
            raise ValueError(f"S4 強度 CSV 第 {reader.line_num} 列缺少 ID 或模型，或標註重複")
        models.add(model)
        articles[article][model] = tuple(
            int(row[frame]) if row[frame] else None for frame in FRAME_NAMES
        )
    if len(models) != N_MODELS:
        raise ValueError(f"S4 強度 CSV 應有 {N_MODELS} 個模型，實際為 {sorted(models)}")
    for article, votes in articles.items():
        yield {"article_id": article, "votes": {
            model: dict(zip(FRAME_NAMES, strengths)) for model, strengths in votes.items()
        }}


def _summary(counts):
    # Counts correspond to the binary pairs 00, 01, 10, 11.
    neither, second_only, first_only, both = counts
    n = sum(counts)
    disagreements = first_only + second_only
    positives = 2 * both + disagreements
    negatives = 2 * n - positives
    expected = 2 * positives * negatives / (2 * n * (2 * n - 1)) if n else 0
    return {
        "alpha": 1 - (disagreements / n) / expected if expected else None,
        "n": n,
        "agreement_rate": (neither + both) / n if n else None,
        "pair_counts": {"00": neither, "01": second_only, "10": first_only, "11": both},
    }


def frame_agreement(rows):
    """Pool article-frame pairs for overall alpha and compute each frame separately."""
    counts = [[0, 0, 0, 0] for _ in FRAME_NAMES]
    models = set()
    seen = set()
    total = complete = exact = 0
    for total, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("article_id"), str) or not row["article_id"]:
            raise ValueError(f"第 {total} 筆缺少 article_id")
        article = row["article_id"]
        if article in seen:
            raise ValueError(f"第 {total} 筆 article_id 重複")
        seen.add(article)
        if "votes" not in row:
            raise ValueError(f"第 {total} 筆缺少 votes")
        votes = row["votes"]
        if votes is None:
            continue
        if not isinstance(votes, dict):
            raise ValueError(f"第 {total} 筆 votes 必須是物件或 null")
        if any(not isinstance(model, str) or not model for model in votes):
            raise ValueError(f"第 {total} 筆模型名稱無效")
        models.update(votes)
        if len(models) > N_MODELS:
            raise ValueError(f"第 {total} 筆出現第三個模型，無法維持同一配對")
        strengths = []
        for model in sorted(votes):
            scores = votes[model]
            if not isinstance(scores, dict):
                raise ValueError(f"第 {total} 筆 {model} 的框架強度必須是物件")
            values = [scores.get(frame) for frame in FRAME_NAMES]
            if any(value is not None and (type(value) is not int or not 0 <= value <= 3)
                   for value in values):
                raise ValueError(f"第 {total} 筆 {model} 的框架強度須為 0–3 或 null")
            strengths.append(values)
        if len(strengths) != N_MODELS or any(None in values for values in strengths):
            continue
        complete += 1
        same = True
        for tally, first, second in zip(counts, *strengths):
            pair = 2 * (first >= PRESENT_AT) + (second >= PRESENT_AT)
            tally[pair] += 1
            same &= pair in (0, 3)
        exact += same

    return {
        "total_articles": total,
        "paired_articles": complete,
        "excluded_articles": total - complete,
        "models": sorted(models),
        "present_at": PRESENT_AT,
        "overall": _summary([sum(column) for column in zip(*counts)]),
        "per_frame": {frame: _summary(tally) for frame, tally in zip(FRAME_NAMES, counts)},
        "exact_set_agreement_rate": exact / complete if complete else None,
    }

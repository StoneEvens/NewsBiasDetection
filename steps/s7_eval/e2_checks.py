"""E2：主題分類的多類別與逐主題 nominal α。"""
import json
from collections import Counter

from common.models import CAP_PREFIX, N_MODELS, topic_keys
from common.paths import REPO_ROOT

CAP_CATEGORIES = REPO_ROOT / "steps/s3_topics/resources/cap/categories.json"


def _nominal_alpha(n, disagreements, label_counts):
    if not n:
        return None
    n_labels = 2 * n
    expected = (n_labels ** 2 - sum(count ** 2 for count in label_counts)) / (n_labels * (n_labels - 1))
    return 1 - (disagreements / n) / expected if expected else None


def _paired_counts(rows):
    models = []
    pairs = Counter()
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"第 {line} 筆必須是 object")
        keys = sorted(topic_keys(row))
        if len(keys) != N_MODELS or (models and keys != models):
            raise ValueError(f"第 {line} 筆必須使用相同的 {N_MODELS} 個模型欄位，實際為 {keys}")
        models = keys
        values = tuple(row[CAP_PREFIX + key] for key in keys)
        if any(value is not None and type(value) is not int for value in values):
            raise ValueError(f"第 {line} 筆模型標籤必須是整數或 null")
        if None not in values:
            pairs[values] += 1
    return models, pairs


def _per_topic(pairs, valid_count, models, counts):
    categories = json.loads(CAP_CATEGORIES.read_text(encoding="utf-8"))["categories"]
    names = {int(category["name"]): category["definition"].split("：")[0].split(" ")[0].split("（")[0]
             for category in categories}
    first_counts, second_counts = Counter(), Counter()
    for (first, second), count in pairs.items():
        first_counts[first] += count
        second_counts[second] += count
    result = {}
    for code in sorted(names.keys() | counts.keys()):
        both = pairs[code, code]
        first_only = first_counts[code] - both
        second_only = second_counts[code] - both
        one_selected = first_only + second_only
        positives = counts[code]
        result[str(code)] = {
            "name": names.get(code, str(code)),
            "alpha": _nominal_alpha(valid_count, one_selected,
                                   (positives, 2 * valid_count - positives)),
            "agreement_rate": (valid_count - one_selected) / valid_count if valid_count else None,
            "n": valid_count,
            "selected_by": dict(zip(models, (first_counts[code], second_counts[code]))),
            "both_selected": both,
            "one_selected": one_selected,
        }
    return result


def s3_eval(s3_topics_v1):
    """輸入：已讀取的 S3 資料，格式為 list[dict]。"""
    total = len(s3_topics_v1)

    models, pairs = _paired_counts(s3_topics_v1)
    valid_count = sum(pairs.values())
    missing_count = total - valid_count
    consensus_count = sum(count for (a, b), count in pairs.items() if a == b)
    consensus_rate = consensus_count / total if total else None

    counts = Counter()
    for (first, second), count in pairs.items():
        counts[first] += count
        counts[second] += count
    alpha = _nominal_alpha(valid_count, valid_count - consensus_count, counts.values())

    # 參考區間
    if total == 0:
        interpretation = "無法判讀：資料為空"
    elif valid_count == 0:
        interpretation = "無法判讀：沒有兩模型皆有標籤的文章"
    elif alpha is None:
        interpretation = "無法判讀：所有有效標籤皆相同，α 無法定義"
    elif alpha >= 0.800:
        interpretation = "可支持較可靠的研究推論"
    elif alpha >= 0.667:
        interpretation = "暫時性結論，需謹慎"
    else:
        interpretation = "應檢查分歧與標註規則"

    # 印出結果
    print("S3 主題分類評估")
    print(f"總篇數：{total}")
    print(f"兩模型皆有有效標籤：{valid_count}")
    print(f"至少一個模型缺值：{missing_count}")
    print()

    if consensus_rate is None:
        print("共識率：無法計算（0/0）")
    else:
        print(
            f"共識率：{consensus_rate:.2%}"
            f"（{consensus_count}/{total}）"
        )

    alpha_text = "無法定義" if alpha is None else f"{alpha:.4f}"
    print(f"Krippendorff's α：{alpha_text}")
    print(f"參考解讀：{interpretation}")
    print()
    print("注意：以上衡量兩模型一致性，不代表分類正確。")

    return {
        "total": total,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "consensus_count": consensus_count,
        "consensus_rate": consensus_rate,
        "alpha": alpha,
        "interpretation": interpretation,
        "per_topic": _per_topic(pairs, valid_count, models, counts),
    }

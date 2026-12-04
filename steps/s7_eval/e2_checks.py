"""E2：主題分類一致性，獨立版本，計算與回傳格式沿用原 s3_eval。"""
from collections import Counter

from common.models import topic_codes


def s3_eval(s3_topics_v1):
    """輸入：已讀取的 S3 資料，格式為 list[dict]。"""
    total = len(s3_topics_v1)

    # 保留兩模型皆有標籤的文章，包含不一致的文章；兩個模型的欄位 cap_code_<模型鍵> 依 config 而定
    #（Plan C，common.models.topic_codes）
    pairs = [
        tuple(codes)
        for codes in (topic_codes(row) for row in s3_topics_v1)
        if all(c is not None for c in codes)
    ]

    valid_count = len(pairs)
    missing_count = total - valid_count
    consensus_count = sum(a == b for a, b in pairs)
    consensus_rate = consensus_count / total if total else None

    # Krippendorff's alpha（nominal）
    alpha = None

    if valid_count:
        observed_disagreement = (
            sum(a != b for a, b in pairs) / valid_count
        )

        counts = Counter(
            label for pair in pairs for label in pair
        )
        n_labels = 2 * valid_count

        expected_disagreement = (
            n_labels ** 2
            - sum(count ** 2 for count in counts.values())
        ) / (n_labels * (n_labels - 1))

        if expected_disagreement > 0:
            alpha = (
                1 - observed_disagreement / expected_disagreement
            )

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
    }

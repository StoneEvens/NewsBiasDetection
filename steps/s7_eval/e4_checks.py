"""研究方法 E4（T4）：microframe 特徵可用性與軸間冗餘。"""
import numpy as np


def e4(scores, article_ids, axes, expected_article_ids=None,
       feature="bias", correlation_threshold=0.9):
    """檢查已讀取的 S5 分數矩陣，印出結果並回傳 dict。

    scores：N×K 矩陣，列順序對應 article_ids，欄順序對應 axes。
    article_ids：N 個唯一文章 ID，沿用上游，不另編。
    axes：K 個 dict，含 axis_id、pole_neg、pole_pos、source、included(bool)。
    expected_article_ids：可選，上游「原本應計分」的文章 ID，用來算涵蓋率。
    feature：bias 或 intensity；一次檢查一種分數。
    correlation_threshold：高相關的診斷門檻，不會自動刪軸。

    只分析 included=True 的欄。NaN/Infinity 如實報告；相關計算排除含缺值或
    恆定的整欄，不自行補值。若要據此選軸，請只傳入 train 的文章列。
    """
    if feature not in ("bias", "intensity"):
        raise ValueError("feature 必須是 bias 或 intensity")
    if not 0 < correlation_threshold <= 1:
        raise ValueError("correlation_threshold 必須介於 0（不含）與 1 之間")

    ids = list(article_ids)
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("article_ids 必須是唯一的非空字串")
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape != (len(ids), len(axes)):
        raise ValueError("scores 必須是 N×K，列數對應 article_ids、欄數對應 axes")
    if len(ids) == 0 or len(axes) == 0:
        raise ValueError("至少需要一篇文章與一條語意軸")

    axis_ids = []
    included_columns = []
    for k, axis in enumerate(axes):
        for field in ("axis_id", "pole_neg", "pole_pos", "source"):
            if not isinstance(axis.get(field), str) or not axis[field].strip():
                raise ValueError(f"axes 第 {k + 1} 列缺少有效的 {field}")
        if axis["pole_neg"] == axis["pole_pos"]:
            raise ValueError("語意軸的兩端不能相同")
        if type(axis.get("included")) is not bool:
            raise ValueError("included 必須是 bool")
        axis_ids.append(axis["axis_id"])
        if axis["included"]:
            included_columns.append(k)
    if len(set(axis_ids)) != len(axis_ids):
        raise ValueError("axis_id 不得重複")
    if not included_columns:
        raise ValueError("至少需要一條 included=True 的語意軸")

    active_ids = [axis_ids[k] for k in included_columns]
    values = matrix[:, included_columns]
    finite = np.isfinite(values)
    valid_rows = finite.all(axis=1)
    valid_ids = {ids[i] for i in range(len(ids)) if valid_rows[i]}

    expected_count = coverage = None
    missing_ids = unexpected_ids = None
    if expected_article_ids is not None:
        expected = list(expected_article_ids)
        if any(not isinstance(i, str) or not i.strip() for i in expected) or len(set(expected)) != len(expected):
            raise ValueError("expected_article_ids 必須是唯一的非空字串")
        expected_count = len(expected)
        expected_set = set(expected)
        coverage = len(valid_ids & expected_set) / expected_count if expected_count else None
        missing_ids = sorted(expected_set - set(ids))
        unexpected_ids = sorted(set(ids) - expected_set)

    # 相關只使用「全部文章皆為有限數值」且不是常數的軸。
    complete_columns = finite.all(axis=0)
    constant_axes = []
    usable_columns = []
    for k, axis_id in enumerate(active_ids):
        if complete_columns[k]:
            if np.all(values[:, k] == values[0, k]):
                constant_axes.append(axis_id)
            else:
                usable_columns.append(k)

    high_correlation_pairs = []
    if len(ids) >= 2 and len(usable_columns) >= 2:
        correlation = np.corrcoef(values[:, usable_columns], rowvar=False)
        for i, a in enumerate(usable_columns):
            for j in range(i + 1, len(usable_columns)):
                r = float(correlation[i, j])
                if abs(r) >= correlation_threshold:
                    high_correlation_pairs.append({
                        "axis_a": active_ids[a], "axis_b": active_ids[usable_columns[j]],
                        "correlation": r,
                    })

    nonfinite_count = int((~finite).sum())
    metrics = [
        {"node": "E4", "metric": name, "value": value, "threshold": threshold,
         "passed": passed, "n": len(ids), "note": "T4 特徵診斷；高相關不自動刪軸"}
        for name, value, threshold, passed in (
            ("included_axes", len(active_ids), None, None),
            ("article_coverage", coverage, None, None),
            ("nonfinite_values", nonfinite_count, 0, nonfinite_count == 0),
            ("constant_axes", len(constant_axes), None, None),
            ("high_correlation_pairs", len(high_correlation_pairs), None, None),
        )
    ]
    print("E4（T4）：microframe 特徵可用性與冗餘檢查")
    print(f"矩陣文章數：{len(ids)}；納入軸數：{len(active_ids)}")
    print(f"全部納入軸均可計分的文章數：{int(valid_rows.sum())}")
    print(f"文章涵蓋率：{coverage:.2%}" if coverage is not None else "文章涵蓋率：未提供有效的應計分文章清單，無法計算")
    print(f"非有限分數數量：{nonfinite_count}")
    print(f"常數軸：{constant_axes}")
    print(f"高度相關軸對：{len(high_correlation_pairs)}（|r| >= {correlation_threshold}）")

    return {
        "total": len(ids), "axis_count": len(active_ids), "feature": feature,
        "valid_article_count": int(valid_rows.sum()), "expected_article_count": expected_count,
        "article_coverage": coverage, "missing_article_ids": missing_ids,
        "unexpected_article_ids": unexpected_ids,
        "nonfinite_value_count": nonfinite_count,
        "invalid_article_ids": [ids[i] for i in range(len(ids)) if not valid_rows[i]],
        "nonfinite_axis_ids": [active_ids[k] for k in range(len(active_ids)) if not complete_columns[k]],
        "constant_axes": constant_axes,
        "correlation_axis_count": len(usable_columns),
        "correlation_threshold": correlation_threshold,
        "high_correlation_pairs": high_correlation_pairs,
        "metrics": metrics,
        "note": "僅檢查已提供的分數與索引；不核驗原始向量覆蓋、不判定語意合理性，不自動刪軸。相關使用完整非恆定欄，計算採 float64。",
    }

"""在最新版交付檔上跑一個評估節點。

    python -m steps.s7_eval.run E1
    python -m steps.s7_eval.run E2
    python -m steps.s7_eval.run E3 --input frames.jsonl --output-dir output/s7
    python -m steps.s7_eval.run E4
    python -m steps.s7_eval.run E6c --input topic_control.json

目前接好 E1、E2、E3、E4、E6c，其他節點尚未接線。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from steps.s7_eval import NODES, _write_metrics, write_metrics


def _e1():
    from steps.s2_preprocess import load_articles
    return (load_articles(),)


def _e2():
    from steps.s3_topics import load_topics
    return (load_topics(),)


def _e3_source():
    from common.paths import data_path, latest_version
    version = latest_version("s4", "frames_llm")
    return data_path("s4", "frames_llm", version)


INPUTS = {"E1": _e1, "E2": _e2, "E3": _e3_source}


def _e4():
    from steps.s7_eval.e4_io import load_inputs
    return load_inputs()


INPUTS["E4"] = _e4


def _topic_control():
    from steps.s7_eval.topic_control_io import load_inputs
    return load_inputs()[0]


INPUTS["E6c"] = _topic_control


def _write_topic_control_delivery(metrics, result, source_path, csv_path, data):
    from common.contracts import validate
    from common.io import write_jsonl, write_sidecar
    from common.paths import data_path, latest_version
    from steps.s7_eval.e4_io import source_hashes

    rows = [m.row() for m in metrics]
    errors = validate("s7_metrics", rows)
    if errors:
        raise ValueError("; ".join(errors))
    try:
        version = latest_version("s7", "e6c_metrics") + 1
    except FileNotFoundError:
        version = 1
    typed = data_path("s7", "e6c_metrics", version)
    raw = data_path("s7", "e6c_result", version, "json")
    if raw.exists():
        raise FileExistsError(f"{raw} 已存在")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    write_jsonl(typed, rows)
    with raw.open("x", encoding="utf-8") as destination:
        destination.write(payload)
    code = [Path(__file__).with_name(name) for name in (
        "run.py", "nodes.py", "topic_control_io.py", "topic_control_checks.py", "e6a_checks.py")]
    params = {"source_and_code_sha256": source_hashes([source_path, *code]),
              "min_per_class": result["min_per_class"], "frame_order": result["frame_names"],
              "split_or_scope": data.get("scope", data.get("split", "unspecified")),
              "data_kind": data.get("data_kind", "unspecified")}
    issues = ["來源須預先對齊同一文章與框架欄序；單一 ID 清單不能證明上游實際對齊。",
              "不訓練模型、不調 threshold；只降低 Topic R² 不代表成功；沒有 paired bootstrap CI。"]
    for path in (typed, raw, csv_path):
        write_sidecar(path, params=params, n_rows=result["total"] if path == raw else len(rows),
                      checks=["s7_metrics 契約通過；完整 result 格式與 evaluation_v2 相同"], known_issues=issues)
    print(f"已寫入型別化交付檔 {typed}")
    print(f"已寫入完整結果 {raw}")


def _versioned_metric_paths(node, output_dir):
    from common.paths import data_path

    key = node.lower()
    if output_dir is None:
        output_dir = data_path("s7", f"{key}_metrics", 1).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"s7_{key}_(?:metrics|result)_v(\d+)")
    versions = (pattern.fullmatch(path.stem) for path in output_dir.iterdir())
    version = 1 + max((int(match[1]) for match in versions if match), default=0)
    return (output_dir / data_path("s7", f"{key}_metrics", version).name,
            output_dir / data_path("s7", f"{key}_result", version, "json").name)


def _write_e2_delivery(metrics, result, source_path, output_dir):
    from common.contracts import validate
    from common.io import write_jsonl, write_sidecar

    rows = [m.row() for m in metrics]
    errors = validate("s7_metrics", rows)
    if errors:
        raise ValueError("; ".join(errors))
    typed, raw = _versioned_metric_paths("E2", output_dir)
    with raw.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    write_jsonl(typed, rows)
    params = {"input": str(source_path) if source_path else "S3 load_topics() 最新交付檔",
              "function": "整體 nominal α 沿用 evaluation_v2；逐主題用該類對其餘類別的二元 nominal α",
              "consensus_denominator": "all input rows, including missing labels"}
    for path in (typed, raw):
        write_sidecar(path, params=params, n_rows=int(result["total"]),
                      checks=["s7_metrics 契約通過"],
                      known_issues=["alpha 的參考區間不是研究及格線；一致性不等於分類正確率。"])
    print(f"已寫入型別化交付檔 {typed}")
    print(f"已寫入整體與逐主題結果 {raw}")


def _write_e3_delivery(metrics, result, source_path, output_dir):
    from common.contracts import validate
    from common.io import write_jsonl, write_sidecar
    from steps.s7_eval.e4_io import source_hashes

    rows = [metric.row() for metric in metrics]
    errors = validate("s7_metrics", rows)
    if errors:
        raise ValueError("; ".join(errors))
    typed, raw = _versioned_metric_paths("E3", output_dir)
    params = {"input": str(source_path.resolve()), "source_sha256": source_hashes([source_path]),
              "models": result["models"],
              "overall_unit": "article × frame", "paired_articles": result["paired_articles"],
              "excluded_articles": result["excluded_articles"]}
    if "score_levels" in result:
        params.update({"score_levels": result["score_levels"], "alpha_distance": "ordinal",
                       "kappa_weights": result["kappa_weights"], "matrix_rows": result["matrix_rows"],
                       "matrix_columns": result["matrix_columns"]})
    else:
        params["present_at"] = result["present_at"]
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with raw.open("x", encoding="utf-8") as destination:
        destination.write(payload)
    write_jsonl(typed, rows)
    csv_path = _write_metrics(metrics, "E3", raw.parent)
    for path in (typed, raw, csv_path):
        write_sidecar(path, params=params, n_rows=result["total_articles"] if path == raw else len(rows),
                      checks=["s7_metrics 契約通過"],
                      known_issues=["本次衡量雙模型標註信度。人工效度另行驗證。"])
        print(f"已寫入 {path}")


def _write_e4_delivery(metrics, inputs, csv_path, result):
    from common.contracts import validate
    from common.io import write_jsonl, write_sidecar
    from common.paths import data_path, latest_version
    from steps.s7_eval.e4_io import source_hashes

    rows = [m.row() for m in metrics]
    errors = validate("s7_metrics", rows)
    if errors:
        raise ValueError("; ".join(errors))
    try:
        version = latest_version("s7", "e4_metrics") + 1
    except FileNotFoundError:
        version = 1
    output = data_path("s7", "e4_metrics", version)
    raw = data_path("s7", "e4_result", version, "json")
    if raw.exists():
        raise FileExistsError(f"{raw} 已存在，不能覆蓋完整結果")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    write_jsonl(output, rows)
    with raw.open("x", encoding="utf-8") as destination:
        destination.write(payload)
    scores = inputs[1]
    sources = scores["source_files"] + [Path(__file__), Path(__file__).with_name("nodes.py"),
                                         Path(__file__).with_name("e4_io.py"), Path(__file__).with_name("e4_checks.py")]
    params = {"feature": "bias", "correlation_threshold": 0.9,
              "source_and_code_sha256": source_hashes(sources)}
    issues = ["不驗證框架語意覆蓋、人工合理性或隨機軸優勢；全資料診斷不作選軸調參。"]
    if scores["expected_article_ids"] is None:
        issues.append("未提供應計分清單，article_coverage 為 null。")
    checks = ["s7_metrics 型別與欄位契約通過；不表示研究成功",
              *[f"{m.metric}: value={m.value}, passed={m.passed}" for m in metrics]]
    for path in (output, csv_path, raw):
        write_sidecar(path, params=params, n_rows=result["total"] if path == raw else len(rows),
                      checks=checks, known_issues=issues)
    print(f"已寫入型別化交付檔 {output}")
    print(f"已寫入與 evaluation_v2 同欄位的完整結果 {raw}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("node", choices=sorted(NODES))
    p.add_argument("--input", type=Path, help="E2：JSONL；E3：S4 JSONL 或原始強度 CSV；E6c：模型輸出 JSON")
    p.add_argument("--output-dir", type=Path, help="E2／E3：直接指定 S7 輸出資料夾")
    p.add_argument("--strength-agreement", action="store_true",
                   help="E3：直接以 0–3 強度算 ordinal α 和線性加權 κ")
    p.add_argument("--min-per-class", type=int, help="Topic Control：覆寫每 Topic×Frame 正負例最低數量，預設 5")
    p.add_argument("--score-dir", type=Path, help="E4：S5 分數資料夾，預設 <NBD_DATA>/s5/score")
    p.add_argument("--expected-docs", type=Path, help="E4：應計分文章 CSV，含 doc_id 或 article_id")
    a = p.parse_args(argv)
    if a.input is not None and a.node not in ("E2", "E3", "E6c"):
        p.error("--input 僅供 E2／E3／E6c 使用")
    if a.output_dir is not None and a.node not in ("E2", "E3"):
        p.error("--output-dir 僅供 E2／E3 使用")
    if a.strength_agreement and a.node != "E3":
        p.error("--strength-agreement 僅供 E3 使用")
    if a.min_per_class is not None and a.node != "E6c":
        p.error("--min-per-class 僅供 E6c 使用")
    if a.node != "E4" and (a.score_dir is not None or a.expected_docs is not None):
        p.error("--score-dir 與 --expected-docs 僅供 E4 使用")
    if a.node not in INPUTS:
        print(f"{a.node} 的輸入還沒接好，見 steps/s7_eval/run.py 的 INPUTS")
        return 2
    try:
        if a.node == "E3":
            from steps.s7_eval.e3_checks import frame_agreement, frame_strength_agreement, read_frame_votes
            from steps.s7_eval.nodes import e3_metrics, e3_strength_metrics
            source_path = a.input if a.input is not None else INPUTS[a.node]()
            votes = read_frame_votes(source_path)
            if a.strength_agreement:
                result = frame_strength_agreement(votes)
                metrics = e3_strength_metrics(result)
            else:
                result = frame_agreement(votes)
                metrics = e3_metrics(result)
            print(f"E3：共 {result['total_articles']} 篇，有效配對 {result['paired_articles']} 篇，"
                  f"缺完整標註 {result['excluded_articles']} 篇")
            for metric in metrics:
                print(f"{metric.metric}\t{metric.value}\tn={metric.n}")
            _write_e3_delivery(metrics, result, source_path, a.output_dir)
            return 0
        if a.node == "E6c":
            from steps.s7_eval.topic_control_io import load_inputs
            inputs, source_path = load_inputs(a.input, a.min_per_class)
        elif a.node == "E2" and a.input is not None:
            topics = []
            with a.input.open(encoding="utf-8-sig") as source:
                for line_no, line in enumerate(source, 1):
                    if line.strip():
                        try:
                            topics.append(json.loads(line))
                        except ValueError as exc:
                            raise ValueError(f"第 {line_no} 行 JSON 格式錯誤：{exc}") from exc
            inputs = (topics,)
        elif a.node == "E4" and (a.score_dir is not None or a.expected_docs is not None):
            from steps.s7_eval.e4_io import load_inputs
            inputs = load_inputs(a.score_dir, a.expected_docs)
        else:
            inputs = INPUTS[a.node]()
        if a.node == "E4":
            # 先保留完整 dict，再轉成 Metric；相關矩陣只計算一次。
            from steps.s7_eval.nodes import Metric, evaluate_e4
            result = evaluate_e4(inputs[0], inputs[1])
            metrics = [Metric(**row) for row in result["metrics"]]
        elif a.node == "E6c":
            from steps.s7_eval.nodes import evaluate_topic_control, topic_control_metrics
            result = evaluate_topic_control(inputs[0])
            metrics = topic_control_metrics(result)
        elif a.node == "E2":
            from steps.s7_eval.e2_checks import s3_eval
            from steps.s7_eval.nodes import e2_metrics
            result = s3_eval(inputs[0])
            metrics = e2_metrics(result)
        else:
            metrics = NODES[a.node](*inputs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    for m in metrics:
        print(f"{m.node}\t{m.metric}\t{m.value}\tpassed={m.passed}")
    output = (write_metrics(metrics, a.node) if a.output_dir is None
              else _write_metrics(metrics, a.node, a.output_dir))
    print(f"已寫入 {output}")
    if a.node == "E4":
        _write_e4_delivery(metrics, inputs, output, result)
    elif a.node == "E2":
        _write_e2_delivery(metrics, result, a.input, output.parent.parent)
    elif a.node == "E6c":
        _write_topic_control_delivery(metrics, result, source_path, output, inputs[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())

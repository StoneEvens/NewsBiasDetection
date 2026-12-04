"""tools/contract_migration (Plan C): model keys in s3_topics and s4_frames_llm."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "contract_migration"))
sys.path.insert(0, str(ROOT))

from common.frames import FRAME_NAMES  # noqa: E402
from migrate import model_keys, parse_map  # noqa: E402


def _write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_model_keys(tmp_path):
    data, out = tmp_path / "old", tmp_path / "new"
    t = {"article_id": "a", "cap_code_gpt": 3, "cap_code_gemma": 3, "cap_code": 3, "cap_label": "x",
         "agree": True, "in_scope": True, "analysis_value": None}
    v = {f: 0 for f in FRAME_NAMES}
    f = {"article_id": "a", "frames": [], "frames_all": [], "votes": {"gpt": v, "gemma": v}, "agreement": None}
    _write(data / "s3" / "s3_topics_v1.jsonl", [t])
    (data / "s3" / "s3_topics_v1.md").write_text("# s3\n", encoding="utf-8")
    _write(data / "s4" / "s4_frames_llm_v2.jsonl", [f])
    (data / "s5").mkdir()
    (data / "s5" / "s5_axes_v1.csv").write_text("axis_id\n", encoding="utf-8")
    m = parse_map("gpt=gptoss,gemma=gemma")
    model_keys(data, out, m, m)
    t2 = json.loads((out / "s3" / "s3_topics_v1.jsonl").read_text(encoding="utf-8"))
    f2 = json.loads((out / "s4" / "s4_frames_llm_v2.jsonl").read_text(encoding="utf-8"))
    assert "cap_code_gptoss" in t2 and "cap_code_gpt" not in t2 and t2["cap_code_gemma"] == 3
    assert sorted(f2["votes"]) == ["gemma", "gptoss"]
    assert "gpt -> gptoss" in (out / "s3" / "s3_topics_v1.md").read_text(encoding="utf-8")
    assert (out / "s5" / "s5_axes_v1.csv").exists()
    assert "cap_code_gpt" in (data / "s3" / "s3_topics_v1.jsonl").read_text(encoding="utf-8")   # untouched

"""Move existing deliverables to the current contract (a tool, not a pipeline step).

    python tools/contract_migration/migrate.py model-keys --data <folder> --out <new folder> \
        --s3 gpt=gptoss,gemma=gemma --s4 gpt=gptoss,gemma=gemma

model-keys (Plan C, decided 3 Dec): the two models' fields are named after the model keys in the
config instead of the fixed gpt / gemma (D-020, D-022). Renames, in <folder>/s3/s3_topics_v*.jsonl,
cap_code_<old> -> cap_code_<new>, and in <folder>/s4/s4_frames_llm_v*.jsonl the keys of votes.
The keys must match the config that produced the files (cap.models[].key; S4 uses the same keys);
for 士瑋's 1 Dec run: gptoss and gemma.

Nothing is changed in place: every file of <folder> is copied to <out> under the same name (the
two kinds above rewritten, their .md sidecar extended with a note), and the result is checked
against common/contracts.py. Then point NBD_DATA at <out>. More migrations (e.g. the Cook split)
can be added as further commands.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.contracts import validate  # noqa: E402


def parse_map(text: str) -> dict[str, str]:
    """"gpt=gptoss,gemma=gemma" -> {"gpt": "gptoss", "gemma": "gemma"}."""
    out = {}
    for part in filter(None, (p.strip() for p in (text or "").split(","))):
        old, _, new = part.partition("=")
        if not old or not new or not new.isidentifier():
            raise ValueError(f"expected old=new with a key of letters, digits or _, got {part!r}")
        out[old.strip()] = new.strip()
    return out


def rename_topics(row: dict, m: dict[str, str]) -> dict:
    out = {}
    for k, v in row.items():
        old = k[len("cap_code_"):] if k.startswith("cap_code_") else None
        out[f"cap_code_{m[old]}" if old in m else k] = v
    return out


def rename_votes(row: dict, m: dict[str, str]) -> dict:
    if row.get("votes") is None:
        return row
    return {**row, "votes": {m.get(k, k): v for k, v in row["votes"].items()}}


def rewrite(src: Path, dst: Path, fn, m: dict[str, str], contract: str) -> int:
    rows = [fn(json.loads(line), m) for line in src.open(encoding="utf-8") if line.strip()]
    errs = validate(contract, rows)
    if errs:
        raise RuntimeError(f"{src.name} does not pass {contract} after renaming:\n  - " + "\n  - ".join(errs[:10]))
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    side = src.with_suffix(".md")
    note = (f"\n- 遷移（{datetime.now():%Y-%m-%d %H:%M}，tools/contract_migration model-keys）：模型欄位改名 "
            + "、".join(f"{a} -> {b}" for a, b in m.items()) + "；內容不變\n")
    if side.exists():
        dst.with_suffix(".md").write_text(side.read_text(encoding="utf-8") + note, encoding="utf-8")
    else:
        dst.with_suffix(".md").write_text(f"# {dst.name}\n{note}", encoding="utf-8")
    return len(rows)


def model_keys(data: Path, out: Path, s3: dict[str, str], s4: dict[str, str]) -> None:
    if out.resolve() == data.resolve():
        raise ValueError("--out must be a new folder; nothing is changed in place")
    done = set()
    for src in sorted(data.glob("s3/s3_topics_v*.jsonl")) if s3 else []:
        (out / "s3").mkdir(parents=True, exist_ok=True)
        print(f"{src.relative_to(data)}: {rewrite(src, out / 's3' / src.name, rename_topics, s3, 's3_topics')} rows")
        done |= {src, src.with_suffix(".md")}
    for src in sorted(data.glob("s4/s4_frames_llm_v*.jsonl")) if s4 else []:
        (out / "s4").mkdir(parents=True, exist_ok=True)
        print(f"{src.relative_to(data)}: {rewrite(src, out / 's4' / src.name, rename_votes, s4, 's4_frames_llm')} rows")
        done |= {src, src.with_suffix(".md")}
    for src in data.rglob("*"):
        if src.is_file() and src not in done:
            dst = out / src.relative_to(data)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("model-keys", help="name the two models' fields after the config's model keys")
    mk.add_argument("--data", required=True, type=Path, help="folder with s2/ .. s5/ (the old files)")
    mk.add_argument("--out", required=True, type=Path, help="new folder for the migrated copy")
    mk.add_argument("--s3", default="", help="old=new for s3_topics' cap_code_<key>, e.g. gpt=gptoss,gemma=gemma")
    mk.add_argument("--s4", default="", help="old=new for s4_frames_llm's votes keys")
    a = p.parse_args(argv)
    model_keys(a.data, a.out, parse_map(a.s3), parse_map(a.s4))
    print(f"Done: {a.out}. Point NBD_DATA there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

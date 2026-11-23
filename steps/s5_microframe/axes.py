"""Axis files: reading and checking them.

An axis file (axes/*.csv) has one row per axis:
    axis_id                  unique name, e.g. illegal|legal
    left, right              the two pole words; synonyms separated by "/" (非法/違法)
    label_left, label_right  optional readable names for the poles (e.g. English)
A positive score on an axis will mean "closer to the right pole".
"""
import pandas as pd

REQUIRED = ["axis_id", "left", "right"]
OPTIONAL = ["label_left", "label_right"]


def pole_words(value):
    """The synonyms of one pole: "非法/違法" -> ["非法", "違法"]."""
    return [w.strip() for w in str(value).split("/") if w.strip()]


def check_axes(df):
    """Return a list of problems (empty = the file is fine)."""
    problems = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return [f"missing column(s): {', '.join(missing)}"]
    if df.empty:
        problems.append("no axes in the file")
    dup = df["axis_id"][df["axis_id"].duplicated()].unique()
    if len(dup):
        problems.append(f"duplicate axis_id: {', '.join(map(str, dup[:10]))}")
    for i, r in df.iterrows():
        row = i + 2                     # line number in the file (header is line 1)
        if not str(r["axis_id"]).strip():
            problems.append(f"line {row}: empty axis_id")
        left, right = pole_words(r["left"]), pole_words(r["right"])
        if not left or not right:
            problems.append(f"line {row} ({r['axis_id']}): empty pole")
        elif set(left) & set(right):
            problems.append(f"line {row} ({r['axis_id']}): the same word on both poles")
    return problems


def load_axes(path):
    """Read and check an axis file; raises ValueError listing every problem found."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    for c in df.columns:
        df[c] = df[c].str.strip()
    problems = check_axes(df)
    if problems:
        raise ValueError(f"{path} has {len(problems)} problem(s):\n  " + "\n  ".join(problems))
    return df[[c for c in REQUIRED + OPTIONAL if c in df.columns]].reset_index(drop=True)

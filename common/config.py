"""Shared helpers for the pipeline: config.yaml, output folders, logging and gzipped JSON lines.

The output root is output/ in the repository, or NBD_DATA when set (common.paths.data_root()).
"""
import gzip
import json
import logging
import os
from pathlib import Path

import yaml

log = logging.getLogger("nbd")

# Where each part of a step writes, under output/ (or NBD_DATA). Each step owns output/<step>/;
# steps with several parts get one subfolder per part. The keys are the part names used by
# `python run.py <part>` and cfg.step_dir().
STEP_DIRS = {
    "load": "s1",
    "clean": "s2/clean",
    "segment": "s2/segment",
    "topics": "s3",
    "cook": "s4/cook",
    "llm_labels": "s4/llm_labels",
    "embed": "s5/embed",
    "score": "s5/score",
    "frames": "s6",
}

# Tools outside the pipeline (tools/) write under data/ (data_dir in config.yaml), next to the
# news collector's database and the Cook articles, so output/ holds only the pipeline's results.
TOOL_DIRS = {
    "axis_preparation": "axis_preparation",
}


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")


class Config(dict):
    """The settings from config.yaml; knows the folder the file is in, so that every path in it
    can be written relative to the project."""

    def __init__(self, data, base_dir):
        super().__init__(data)
        self.base_dir = Path(base_dir)

    def path(self, p):
        """A path from the config, resolved against the project folder."""
        p = Path(os.path.expanduser(str(p)))
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    def output_root(self):
        """output_dir from the config if set (tests use this), else NBD_DATA, else output/."""
        if self.get("output_dir"):
            return self.path(self["output_dir"])
        from common.paths import data_root
        return data_root()

    def step_dir(self, step):
        """The output folder of a step, e.g. output/s1/ (created if needed)."""
        d = self.output_root() / STEP_DIRS[step]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tool_dir(self, tool):
        """The output folder of a tool outside the pipeline, e.g. data/axis_preparation/."""
        d = self.path(self.get("data_dir", "data")) / TOOL_DIRS[tool]
        d.mkdir(parents=True, exist_ok=True)
        return d


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f) or {}, path.parent)


def write_jsonl_gz(path, records):
    """Write dicts as gzipped JSON lines; the file only appears once it is complete."""
    tmp = Path(str(path) + ".tmp")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

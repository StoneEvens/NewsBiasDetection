"""Shared helpers: configuration, output folders, logging and file utilities."""
import gzip
import json
import logging
import os
from pathlib import Path

import yaml

log = logging.getLogger("newsbias")

# One output folder per step, numbered in the order the steps run. Steps are added here as
# their plans are built (see docs/plans/).
STEP_DIRS = {
    "load": "01_load",
    "clean": "02_clean",
    "segment": "03_segment",
    "embed": "04_embed",
    "score": "05_score",
    "cook": "06_cook",
    "topics": "07_topics",
    "frames": "08_frames",
    "llm_frames": "08b_llm_frames",
    "llm_labels": "08-1_llm_labels",
}

# Tools outside the pipeline (tools/*.py) write to unnumbered folders, so numbered folders
# belong to pipeline steps only.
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

    def step_dir(self, step):
        """The output folder of a step, e.g. output/01_load/ (created if needed)."""
        d = self.path(self.get("output_dir", "output")) / STEP_DIRS[step]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tool_dir(self, tool):
        """The output folder of a tool outside the pipeline, e.g. output/axis_preparation/."""
        d = self.path(self.get("output_dir", "output")) / TOOL_DIRS[tool]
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

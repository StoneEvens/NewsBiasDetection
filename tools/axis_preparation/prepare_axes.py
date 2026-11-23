"""Axis preparation (a tool, not a pipeline step): select an axis set from a large antonym list.
Run it after S5 (embed); the pipeline reads only the axis file it writes (axes.file in config.yaml).

    python tools/axis_preparation/prepare_axes.py embed            # embed new pole words (needs the GPU; run once)
    python tools/axis_preparation/prepare_axes.py select           # stages 1-5 (CPU); rerun after changing thresholds
    python tools/axis_preparation/prepare_axes.py write --size N   # write the top-N kept axes as an axis file (axes
                                                 # decided 'drop' left out); --out FILE, and
                                                 # --include FILE adds another file's axes
    python tools/axis_preparation/prepare_axes.py confirm --from F # merge F's decision column (frame | description |
                                                 # drop) into steps/s5_microframe/resources/axes/axis_decisions.csv
    python tools/axis_preparation/prepare_axes.py write --sets     # write the frame and description axis files from
                                                 # the decisions

Settings: the axis_preparation section of config.yaml. Results: data/axis_preparation/
(candidates.csv, groups.csv, sizes.csv). The written axis file is used only once axes.file in
config.yaml points to it. See the roadmap (Tool: Axis preparation) and tools/axis_preparation/axis_preparation.py.
"""
import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, setup_logging  # noqa: E402
from tools.axis_preparation import axis_preparation as AS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["embed", "select", "write", "confirm"])
    p.add_argument("--size", type=int, help="number of axes to write (write)")
    p.add_argument("--sets", action="store_true", help="write the frame and description sets (write)")
    p.add_argument("--from", dest="source", help="reviewed file whose decision column to confirm (confirm)")
    p.add_argument("--out", help="axis file to write (write --size; default: output_file)")
    p.add_argument("--include", nargs="*", default=[], help="axis files whose axes are added (write --size)")
    p.add_argument("--config", default=str(PROJECT / "config.yaml"))
    a = p.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    if a.command == "embed":
        print(AS.run_embed(cfg))
    elif a.command == "select":
        AS.run_select(cfg)
    elif a.command == "confirm":
        if not a.source:
            p.error("confirm needs --from FILE")
        AS.confirm(cfg, a.source)
    elif a.sets:
        AS.write_sets(cfg)
    else:
        if not a.size:
            p.error("write needs --size N or --sets")
        AS.write_axes(cfg, a.size, a.out, a.include)


if __name__ == "__main__":
    main()

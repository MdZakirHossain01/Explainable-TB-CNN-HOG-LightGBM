"""Run prepare -> train -> evaluate -> figures -> report for one config.

Usage: python scripts/run_experiments.py --config configs/leakage_safe.yaml [--data-dir data/raw]
"""

import argparse
import sys

from tb_screening.cli import main
from tb_screening.config import load_config


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--models", default="all")
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args(argv)
    from tb_screening.training.fit import run_dir_for  # heavy import kept out of spawned workers

    run_dir = str(run_dir_for(load_config(args.config)))
    prepare = ["prepare-data", "--config", args.config, "--run-dir", run_dir]
    if args.data_dir:
        prepare += ["--data-dir", args.data_dir]
    figures = ["figures", "--run-dir", run_dir] + (["--no-gradcam"] if args.no_gradcam else [])
    for step in (
        prepare,
        ["train", "--config", args.config, "--models", args.models, "--run-dir", run_dir],
        ["evaluate", "--run-dir", run_dir],
        figures,
        ["report", "--run-dir", run_dir],
    ):
        code = main(step)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(run())

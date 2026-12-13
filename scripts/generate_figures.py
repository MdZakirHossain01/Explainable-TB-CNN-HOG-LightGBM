"""Regenerate run figures (`--run-dir`) or architecture diagrams (`--diagrams`)."""

import argparse
import sys

from tb_screening.cli import main

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir")
    p.add_argument("--diagrams", action="store_true")
    p.add_argument("--config", default="configs/leakage_safe.yaml")
    p.add_argument("--out", default="docs/figures")
    a = p.parse_args()
    if a.diagrams:
        sys.exit(main(["diagrams", "--config", a.config, "--out", a.out]))
    if not a.run_dir:
        p.error("--run-dir or --diagrams is required")
    sys.exit(main(["figures", "--run-dir", a.run_dir]))

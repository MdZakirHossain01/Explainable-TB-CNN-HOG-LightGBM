"""Regenerate CSV/JSON/LaTeX tables for a run directory."""

import sys

from tb_screening.cli import main

if __name__ == "__main__":
    sys.exit(main(["tables", *sys.argv[1:]]))

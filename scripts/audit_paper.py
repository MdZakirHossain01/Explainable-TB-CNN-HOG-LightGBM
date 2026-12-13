"""Audit the published numbers (no data needed). Equivalent to `tb-screening audit-paper`."""

import sys

from tb_screening.cli import main

if __name__ == "__main__":
    sys.exit(main(["audit-paper", *sys.argv[1:]]))

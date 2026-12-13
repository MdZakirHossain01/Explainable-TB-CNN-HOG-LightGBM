"""Write reports/post_hoc.json for a run: fusion feature-group share and a fixed 0.5 cutoff view.

Usage: python scripts/post_hoc_analysis.py --run-dir outputs/<run>
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from tb_screening.evaluation.post_hoc import FIXED_CUTOFF, fixed_cutoff_metrics, fusion_group_share


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    preds_path = run_dir / "predictions" / "test_predictions.csv"
    if not preds_path.exists():
        print(f"error: {preds_path} not found; run evaluate first", file=sys.stderr)
        return 2
    result = {
        "note": (
            "Descriptive only. The primary operating point is the frozen threshold chosen on the "
            "calibration split; the 0.5 cutoff on calibrated probability is pre-specified, not "
            "tuned on the test set."
        ),
        "fixed_cutoff": FIXED_CUTOFF,
        "fixed_cutoff_metrics": fixed_cutoff_metrics(pd.read_csv(preds_path)),
    }
    if (run_dir / "models" / "fusion" / "booster.txt").exists():
        result["fusion_feature_groups"] = fusion_group_share(run_dir)
    out = run_dir / "reports" / "post_hoc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(run())

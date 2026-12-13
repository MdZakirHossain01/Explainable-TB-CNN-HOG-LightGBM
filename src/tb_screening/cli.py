"""Command-line interface: ``python -m tb_screening.cli <command> --help``.

Exit codes: 0 success, 1 unexpected error, 2 configuration/data/leakage/freeze error.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from tb_screening.config import MODEL_IDS, ConfigError, load_config

log = logging.getLogger("tb_screening")
EXPECTED_ERRORS: tuple[type[BaseException], ...] = (ConfigError, FileNotFoundError)


def _expected_errors() -> tuple[type[BaseException], ...]:
    from tb_screening.data.download import DownloadError
    from tb_screening.data.manifest import ManifestError
    from tb_screening.data.split import LeakageError, SplitInfeasibleError
    from tb_screening.models.proposed import FrozenModelError
    from tb_screening.training.feature_cache import FeatureCacheError
    from tb_screening.training.fit import SplitUnrecoverableError
    from tb_screening.training.predict import IncompletePredictionsError

    return EXPECTED_ERRORS + (
        DownloadError,
        ManifestError,
        LeakageError,
        SplitInfeasibleError,
        FrozenModelError,
        FeatureCacheError,
        SplitUnrecoverableError,
        IncompletePredictionsError,
    )


def _run_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "config" / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{run_dir} is not a run directory (config/config.yaml missing)")
    cfg = load_config(path, {"model_config_dir": str(run_dir / "config" / "models")})
    return cfg


def _start_run(cfg: dict[str, Any], run_dir: str | None) -> Path:
    from tb_screening.training.fit import init_run, run_dir_for

    target = init_run(cfg, Path(run_dir) if run_dir else run_dir_for(cfg))
    models_src = Path(cfg["model_config_dir"])
    models_dst = target / "config" / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    for yml in models_src.glob("*.yaml"):
        shutil.copyfile(yml, models_dst / yml.name)
    return target


def _models(arg: str | None, cfg: dict[str, Any]) -> list[str]:
    if not arg or arg == "all":
        return list(cfg["models"])
    wanted = [m.strip() for m in arg.split(",") if m.strip()]
    bad = [m for m in wanted if m not in MODEL_IDS]
    if bad:
        raise ConfigError(f"unknown model ids {bad}; choose from {list(MODEL_IDS)}")
    return wanted


# --------------------------------------------------------------------------- commands
def cmd_audit_paper(args: argparse.Namespace) -> int:
    from tb_screening.evaluation.paper_audit import run_audit
    from tb_screening.reporting.provenance import write_manifest
    from tb_screening.reporting.report import audit_markdown, write_latex_report
    from tb_screening.reporting.tables import write_audit_tables
    from tb_screening.reproducibility import atomic_write_json, atomic_write_text
    from tb_screening.visualization.gallery import audit_figures

    out = Path(args.out)
    audit = run_audit(Path(args.ref_dir) if args.ref_dir else None)
    write_audit_tables(audit, out / "tables")
    audit_figures(audit, out / "figures")
    atomic_write_text(out / "audit_report.md", audit_markdown(audit))
    serial = {k: v for k, v in audit.items() if k not in ("published",)}
    serial = {
        k: (v.to_dict(orient="records") if hasattr(v, "to_dict") else v) for k, v in serial.items()
    }
    atomic_write_json(out / "paper_audit.json", serial)
    write_latex_report(out, "Published-number audit", out / "tables", out / "figures")
    write_manifest(
        out,
        "derived_from_published_counts",
        "python -m tb_screening.cli audit-paper --out " + out.as_posix(),
    )
    print(json.dumps(audit["summary"], indent=2, default=str))
    return 0


def cmd_diagrams(args: argparse.Namespace) -> int:
    from tb_screening.reproducibility import atomic_write_json
    from tb_screening.visualization.gallery import diagrams

    cfg = load_config(args.config)
    summary = diagrams(cfg, Path(args.out))
    atomic_write_json(Path(args.out) / "architecture_summary.json", summary)
    for cnn_id, b in summary["backbones"].items():
        print(
            f"{cnn_id:16s} {b['timm_name']:24s} {b['input_size']}px "
            f"emb {b['embedding_dim']} params {b['params'] / 1e6:.2f}M"
        )
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    from tb_screening.data.download import ensure_dataset

    path = ensure_dataset(Path(args.data_dir), download=True, allow_anonymous=args.anonymous)
    print(f"dataset available under {path}")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    from tb_screening.training.fit import prepare_data

    cfg = load_config(args.config)
    run_dir = _start_run(cfg, args.run_dir)
    manifest = prepare_data(cfg, run_dir, args.data_dir, args.download)
    print(f"run directory: {run_dir}")
    print(manifest.groupby(["split", "is_augmented", "label_name"]).size().to_string())
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from tb_screening.training.fit import run_dir_for, run_training

    cfg = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else run_dir_for(cfg)
    _start_run(cfg, str(run_dir))
    start = time.perf_counter()
    bundles = run_training(cfg, run_dir, _models(args.models, cfg))
    print(f"froze {len(bundles)} model(s) in {time.perf_counter() - start:.1f}s under {run_dir}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from tb_screening.evaluation.summary import evaluate
    from tb_screening.reproducibility import atomic_write_json, read_json
    from tb_screening.training.predict import predict_all

    run_dir = Path(args.run_dir)
    cfg = _run_config(run_dir)
    models = [m for m in cfg["models"] if (run_dir / "models" / m).is_dir()]
    missing = [m for m in cfg["models"] if m not in models]
    if missing:
        from tb_screening.models.proposed import FrozenModelError

        raise FrozenModelError(f"models not trained/frozen: {missing}")
    preds = predict_all(run_dir, models)
    source = read_json(run_dir / "config" / "run.json")["data_source"]
    cfg["_source_type"] = "synthetic_test" if source == "synthetic" else "reproduction_run"
    import pandas as pd

    from tb_screening.evaluation.summary import shortcut_baseline, source_name

    manifest = pd.read_csv(run_dir / "manifests" / "manifest.csv")
    originals = manifest[~manifest.is_augmented.astype(bool)]
    sources = dict(
        zip(
            originals.sample_id,
            originals.source_if_available.where(originals.source_if_available.notna(), None),
        )
    )
    metrics = evaluate(preds, cfg, sources=sources)
    if metrics["source_analysis"]["available"]:
        tagged = originals.assign(source=originals.source_if_available.map(source_name))
        metrics["source_shortcut_baseline"] = shortcut_baseline(
            tagged[tagged.split == "test"], tagged[tagged.split == "train"]
        )
    atomic_write_json(run_dir / "reports" / "metrics.json", metrics)
    for m, v in metrics["per_model"].items():
        c = v["confusion"]
        print(
            f"{m:16s} acc {c['accuracy']:.4f} sens {c['sensitivity']:.4f} "
            f"spec {c['specificity']:.4f} auroc {v['raw']['auroc']}"
        )
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from tb_screening.visualization.gallery import run_figures

    run_dir = Path(args.run_dir)
    paths = run_figures(run_dir, _run_config(run_dir), gradcam=not args.no_gradcam)
    print(f"wrote {len(paths)} figure files to {run_dir / 'figures'}")
    return 0


def _run_tables(run_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    import pandas as pd

    from tb_screening.evaluation.paper_audit import run_audit
    from tb_screening.reporting import tables as T
    from tb_screening.reporting.latex import write_table
    from tb_screening.reproducibility import read_json
    from tb_screening.visualization.gallery import error_examples

    metrics = read_json(run_dir / "reports" / "metrics.json")
    audit = run_audit()
    out = run_dir / "tables"
    synthetic = metrics["source_type"] == "synthetic_test"
    note = "SYNTHETIC TEST DATA: software check only, no clinical meaning." if synthetic else None
    built = {
        "Table 1: partition counts, reported vs this run": T.table1_actual_vs_reported(run_dir),
        "Table 2: published vs count-derived vs this run (percent)": T.table2_three_way(
            metrics["per_model"], audit
        ),
        "Extended diagnostic metrics (test set)": T.extended_metrics(metrics["per_model"]),
        "Paired comparisons (fusion vs baselines)": T.paired_table(metrics["paired"]),
        "LightGBM hyperparameters and frozen thresholds": T.hyperparameter_table(
            run_dir, list(metrics["per_model"])
        ),
        "CNN backbones": T.cnn_table(run_dir),
        "Exemplar and error case ids (deterministic selection)": error_examples(
            run_dir, pd.read_csv(run_dir / "predictions" / "test_predictions.csv")
        ),
    }
    per_source, shortcut = T.source_tables(metrics)
    built["Test metrics by upstream source"] = per_source
    built["Source-only shortcut baseline (no pixels used)"] = shortcut
    stems = [
        "table1_counts",
        "table2_three_way",
        "extended_metrics",
        "paired_tests",
        "lightgbm_hyperparameters",
        "cnn_backbones",
        "error_cases",
        "source_stratified",
        "source_shortcut",
    ]
    for (title, df), stem in zip(built.items(), stems):
        write_table(df, out, stem, title, digits=4, notes=note)
    return built


def cmd_tables(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    built = _run_tables(run_dir, _run_config(run_dir))
    print(f"wrote {len(built)} tables (CSV/JSON/TeX) to {run_dir / 'tables'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from tb_screening.reporting.provenance import write_manifest
    from tb_screening.reporting.report import run_markdown, write_latex_report
    from tb_screening.reproducibility import atomic_write_text, read_json

    run_dir = Path(args.run_dir)
    cfg = _run_config(run_dir)
    built = _run_tables(run_dir, cfg)
    source = read_json(run_dir / "reports" / "metrics.json")["source_type"]
    atomic_write_text(run_dir / "reports" / "run_report.md", run_markdown(run_dir, built, source))
    write_latex_report(
        run_dir, f"Run report {run_dir.name}", run_dir / "tables", run_dir / "figures"
    )
    status = read_json(run_dir / "manifests" / "data_status.json")
    write_manifest(
        run_dir,
        source,
        "python -m tb_screening.cli report --run-dir <run>",
        {
            "dataset_fingerprint": status["dataset_fingerprint"],
            "config_hash": read_json(run_dir / "config" / "run.json")["config_hash"],
        },
    )
    print(f"report: {run_dir / 'reports' / 'run_report.md'}")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Full pipeline on SYNTHETIC images, CPU only, no downloads (pretrained=False)."""
    cfg = load_config(args.config)
    if cfg["data"]["source"] != "synthetic" or cfg["cnn"]["pretrained"]:
        raise ConfigError("smoke requires data.source=synthetic and cnn.pretrained=false")
    from tb_screening.training.fit import prepare_data, run_dir_for, run_training

    run_dir = _start_run(cfg, args.run_dir or str(run_dir_for(cfg)))
    start = time.perf_counter()
    prepare_data(cfg, run_dir)
    run_training(cfg, run_dir)
    ns = argparse.Namespace(run_dir=str(run_dir), no_gradcam=args.no_gradcam)
    cmd_evaluate(ns)
    cmd_figures(ns)
    cmd_report(ns)
    print(f"SMOKE OK (synthetic data) in {time.perf_counter() - start:.1f}s: {run_dir}")
    return 0


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tb-screening", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit-paper", help="audit the published numbers (no data needed)")
    a.add_argument("--out", default="outputs/audit")
    a.add_argument("--ref-dir", default=None, help="folder with the transcribed published CSVs")
    a.set_defaults(func=cmd_audit_paper)

    d = sub.add_parser("diagrams", help="architecture diagrams from instantiated stock models")
    d.add_argument("--config", default="configs/leakage_safe.yaml")
    d.add_argument("--out", default="docs/figures")
    d.set_defaults(func=cmd_diagrams)

    s = sub.add_parser("smoke", help="end-to-end CPU smoke run on synthetic images")
    s.add_argument("--config", default="configs/smoke.yaml")
    s.add_argument("--run-dir", default=None)
    s.add_argument("--no-gradcam", action="store_true")
    s.set_defaults(func=cmd_smoke)

    dl = sub.add_parser("download-data", help="download the Kaggle archive (needs credentials)")
    dl.add_argument("--data-dir", default="data/raw")
    dl.add_argument(
        "--anonymous", action="store_true", help="try the public endpoint without credentials"
    )
    dl.set_defaults(func=cmd_download)

    pr = sub.add_parser("prepare-data", help="inventory, duplicate audit, split, augmentation plan")
    pr.add_argument("--config", required=True)
    pr.add_argument("--data-dir", default=None)
    pr.add_argument("--download", action="store_true")
    pr.add_argument("--run-dir", default=None)
    pr.set_defaults(func=cmd_prepare)

    t = sub.add_parser("train", help="preprocess, extract features, fit and freeze models")
    t.add_argument("--config", required=True)
    t.add_argument("--models", default="all", help="'all' or comma-separated model ids")
    t.add_argument("--run-dir", default=None)
    t.set_defaults(func=cmd_train)

    for name, func, helptext in (
        ("evaluate", cmd_evaluate, "predict test set with frozen models"),
        ("figures", cmd_figures, "generate figures from artifacts"),
        ("tables", cmd_tables, "generate CSV/JSON/TeX tables"),
        ("report", cmd_report, "write Markdown + LaTeX run report"),
    ):
        c = sub.add_parser(name, help=helptext)
        c.add_argument("--run-dir", required=True)
        if name == "figures":
            c.add_argument("--no-gradcam", action="store_true")
        c.set_defaults(func=func)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return int(args.func(args) or 0)
    except _expected_errors() as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

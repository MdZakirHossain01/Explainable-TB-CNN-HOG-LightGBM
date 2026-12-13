"""Build and validate the immutable sample manifest.

Every downstream table (features, predictions, metrics) joins on ``sample_id``, never on
directory order. Unreadable files are excluded transparently and listed with a reason.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import numpy as np

from tb_screening.data.duplicates import dhash, thumbnail
from tb_screening.data.io import ImageReadError, read_grayscale
from tb_screening.reproducibility import sha256_file

MANIFEST_COLUMNS = [
    "sample_id",
    "relative_path",
    "sha256",
    "dhash",
    "duplicate_group",
    "patient_id_if_available",
    "source_if_available",
    "label",
    "label_name",
    "split",
    "fold",
    "is_augmented",
    "parent_id",
    "transform_seed",
    "width",
    "height",
]


class ManifestError(ValueError):
    """Raised when a manifest is missing columns or violates an invariant."""


def _class_folders(raw_dir: Path, class_dirs: dict[str, int]) -> dict[Path, tuple[str, int]]:
    wanted = {name.lower(): (name, label) for name, label in class_dirs.items()}
    found: dict[Path, tuple[str, int]] = {}
    for path in sorted(p for p in raw_dir.rglob("*") if p.is_dir()):
        key = path.name.lower()
        if key in wanted:
            found[path] = wanted[key]
    if not found:
        raise ManifestError(
            f"No class folders {sorted(class_dirs)} found under the data directory. "
            "Expected the Kaggle layout <root>/Normal and <root>/Tuberculosis."
        )
    return found


def _read_source_metadata(folder: Path) -> dict[str, str]:
    """Map file stem -> upstream source URL from the Kaggle ``*.metadata.xlsx`` if readable."""
    sources: dict[str, str] = {}
    for meta in folder.parent.glob(f"{folder.name}*.xlsx"):
        try:
            table = pd.read_excel(meta)
        except Exception:  # noqa: BLE001 - optional metadata; absence is recorded, not fatal
            continue
        cols = {c.lower(): c for c in table.columns}
        name_col = cols.get("file name") or cols.get("filename")
        url_col = cols.get("url") or cols.get("source")
        if name_col and url_col:
            for name, url in zip(table[name_col], table[url_col]):
                sources[Path(str(name)).stem.lower()] = str(url)
    return sources


def scan_dataset(
    raw_dir: str | Path,
    class_dirs: dict[str, int],
    allowed_extensions: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Inventory original images; return (manifest, exclusions, duplicate-check thumbnails)."""
    raw_dir = Path(raw_dir).resolve()
    allowed = {e.lower() for e in allowed_extensions}
    records, excluded = [], []
    thumbs: dict[str, np.ndarray] = {}
    for folder, (name, label) in _class_folders(raw_dir, class_dirs).items():
        sources = _read_source_metadata(folder)
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in allowed:
                continue
            resolved = path.resolve()
            if raw_dir not in resolved.parents:
                excluded.append({"relative_path": path.name, "reason": "outside data dir"})
                continue
            rel = resolved.relative_to(raw_dir).as_posix()
            try:
                image = read_grayscale(resolved)
            except ImageReadError as exc:
                excluded.append({"relative_path": rel, "reason": str(exc)})
                continue
            thumbs[f"orig:{rel}"] = thumbnail(image)
            records.append(
                {
                    "sample_id": f"orig:{rel}",
                    "relative_path": rel,
                    "sha256": sha256_file(resolved),
                    "dhash": f"{dhash(image):064x}",
                    "duplicate_group": None,
                    "patient_id_if_available": None,
                    "source_if_available": sources.get(path.stem.lower()),
                    "label": label,
                    "label_name": name,
                    "split": None,
                    "fold": -1,
                    "is_augmented": False,
                    "parent_id": None,
                    "transform_seed": None,
                    "width": int(image.shape[1]),
                    "height": int(image.shape[0]),
                }
            )
    manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    if manifest.empty:
        raise ManifestError("No readable images found.")
    if manifest["sample_id"].duplicated().any():
        raise ManifestError("Duplicate sample_id values in scan.")
    return manifest, pd.DataFrame(excluded, columns=["relative_path", "reason"]), thumbs


def validate_manifest(df: pd.DataFrame) -> None:
    """Check schema and core invariants; raise ManifestError on violation."""
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ManifestError(f"Manifest missing columns: {missing}")
    if df["sample_id"].duplicated().any():
        raise ManifestError("sample_id must be unique")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ManifestError("labels must be 0 (Normal) or 1 (TB)")
    aug = df[df["is_augmented"].astype(bool)]
    if aug["parent_id"].isna().any():
        raise ManifestError("augmented rows must reference a parent_id")
    if not aug["parent_id"].isin(df["sample_id"]).all():
        raise ManifestError("augmented parent_id not present in manifest")


def inventory_counts(df: pd.DataFrame) -> dict[str, int]:
    originals = df[~df["is_augmented"].astype(bool)]
    return {str(k): int(v) for k, v in originals["label_name"].value_counts().items()}

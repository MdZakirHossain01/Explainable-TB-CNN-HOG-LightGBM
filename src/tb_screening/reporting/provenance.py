"""Artifact manifest: hash, generating command, dataset fingerprint and source type per file."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tb_screening.reproducibility import atomic_write_json, sha256_file

SOURCE_TYPES = (
    "published_reference",
    "derived_from_published_counts",
    "reproduction_run",
    "synthetic_test",
    "extension",
)


def build_manifest(
    root: Path,
    source_type: str,
    command: str,
    extra: dict[str, Any] | None = None,
    include: tuple[str, ...] = (
        "figures",
        "tables",
        "reports",
        "predictions",
        "models",
        "manifests",
        "audit",
    ),
) -> dict[str, Any]:
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"source_type must be one of {SOURCE_TYPES}")
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        rel = path.relative_to(root)
        if include and rel.parts[0] not in include and root.name not in include:
            continue
        files.append(
            {"path": rel.as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        )
    return {
        "source_type": source_type,
        "generating_command": command,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
        **(extra or {}),
    }


def write_manifest(
    root: Path, source_type: str, command: str, extra: dict[str, Any] | None = None
) -> Path:
    data = build_manifest(root, source_type, command, extra)
    return atomic_write_json(root / "artifact_manifest.json", data)

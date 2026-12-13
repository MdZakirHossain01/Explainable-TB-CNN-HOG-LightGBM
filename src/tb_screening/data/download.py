"""Dataset acquisition: authenticated Kaggle download or a local manual path.

Credentials are read from ``KAGGLE_USERNAME``/``KAGGLE_KEY`` or ``~/.kaggle/kaggle.json`` and
are never printed, logged or written anywhere. Archives are extracted with path-traversal and
file-type checks; nothing inside the archive is executed.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

KAGGLE_DATASET = "tawsifurrahman/tuberculosis-tb-chest-xray-dataset"
KAGGLE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".xlsx", ".txt", ".md", ".csv"}
MAX_MEMBER_BYTES = 64 * 1024 * 1024


class DownloadError(RuntimeError):
    """Raised when the dataset cannot be obtained or an archive is unsafe."""


def _kaggle_credentials() -> tuple[str, str] | None:
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    cred_file = Path.home() / ".kaggle" / "kaggle.json"
    if cred_file.is_file():
        data = json.loads(cred_file.read_text(encoding="utf-8"))
        if data.get("username") and data.get("key"):
            return data["username"], data["key"]
    return None


def download_kaggle_archive(dest_zip: Path, allow_anonymous: bool = False) -> Path:
    """Download the Kaggle archive to ``dest_zip`` using the official API endpoint."""
    creds = _kaggle_credentials()
    if creds is None and not allow_anonymous:
        raise DownloadError(
            "Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY in the environment "
            "or place kaggle.json in ~/.kaggle, then rerun; alternatively download the archive "
            "manually and pass --data-dir. Accept the dataset terms on Kaggle first."
        )
    request = urllib.request.Request(KAGGLE_URL, headers={"User-Agent": "tb-screening/0.1"})
    if creds is not None:
        token = base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode()
        request.add_header("Authorization", f"Basic {token}")
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_zip.with_suffix(".part")
    try:
        with urllib.request.urlopen(request, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except OSError as exc:
        if tmp.exists():
            tmp.unlink()
        raise DownloadError(f"Kaggle download failed: {exc.__class__.__name__}") from exc
    os.replace(tmp, dest_zip)
    return dest_zip


def safe_extract(archive: Path, dest: Path) -> list[Path]:
    """Extract only allowed file types, refusing absolute paths, ``..`` and oversized members."""
    dest = dest.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                raise DownloadError(f"Unsafe path in archive: {name!r}")
            if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            if info.file_size > MAX_MEMBER_BYTES:
                raise DownloadError(f"Archive member too large: {name!r}")
            target = (dest / name).resolve()
            if dest not in target.parents:
                raise DownloadError(f"Archive member escapes destination: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(target)
    return extracted


def ensure_dataset(data_dir: Path, download: bool, allow_anonymous: bool = False) -> Path:
    """Return a directory holding the class folders, downloading if requested and absent."""
    data_dir = Path(data_dir)
    if any(data_dir.rglob("*.png")):
        return data_dir
    if not download:
        raise DownloadError(
            f"No images under {data_dir}. Download the Kaggle archive and extract it there, "
            "or rerun with --download (requires Kaggle credentials)."
        )
    archive = download_kaggle_archive(data_dir / "tb_chest_xray.zip", allow_anonymous)
    safe_extract(archive, data_dir)
    return data_dir

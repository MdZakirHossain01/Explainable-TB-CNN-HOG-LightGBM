"""Deterministic preprocessing: decode -> resize -> BM3D -> CLAHE -> intensity normalisation.

The order follows paper Sections 2.2-2.3. Figure 2 of the paper labels the denoiser "median";
the detailed method (Section 2.3, Eqs. 1-3) is BM3D, which is what is implemented. No median
filter is substituted. BM3D receives float images in [0, 1]; CLAHE receives uint8; every boundary
converts and clips explicitly.

The cache stores the CLAHE output (uint8, pre-normalisation) so that training-time augmentation
can be applied after denoising/contrast enhancement and before final normalisation.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tb_screening.data.io import read_grayscale, write_png
from tb_screening.reproducibility import sha256_json


@dataclass(frozen=True)
class PreprocessConfig:
    image_size: int = 256
    denoise_method: str = "bm3d"
    sigma: float = 0.02
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    bm3d_step: int = 3
    bm3d_search_window: int = 39

    @classmethod
    def from_cfg(cls, pre: dict[str, Any], sigma: float | None = None) -> PreprocessConfig:
        denoise = pre.get("denoise", {})
        value = sigma if sigma is not None else denoise.get("sigma")
        return cls(
            image_size=int(pre["image_size"]),
            denoise_method=str(denoise.get("method", "bm3d")),
            sigma=float(value if value is not None else 0.02),
            clahe_clip=float(pre["clahe"]["clip_limit"]),
            clahe_grid=int(pre["clahe"]["tile_grid"]),
            bm3d_step=int(denoise.get("step", 3)),
            bm3d_search_window=int(denoise.get("search_window", 39)),
        )

    def digest(self) -> str:
        return sha256_json(asdict(self))[:16]


def resize_pad(image: np.ndarray, size: int) -> np.ndarray:
    """Aspect-preserving resize of the longest side to ``size``, zero-padded to a square."""
    if image.ndim != 2:
        raise ValueError("resize_pad expects a 2-D grayscale image")
    h, w = image.shape
    scale = size / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    out = np.zeros((size, size), dtype=image.dtype)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top : top + new_h, left : left + new_w] = resized
    return out


def to_float01(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        raise TypeError(f"expected uint8, got {image.dtype}")
    return image.astype(np.float32) / 255.0


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(image, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


def bm3d_denoise(
    image01: np.ndarray, sigma: float, step: int = 3, search_window: int = 39
) -> np.ndarray:
    """BM3D (two-pass hard-threshold + Wiener) on a float image in [0, 1].

    ``step``/``search_window`` default to the reference profile (3 / 39). Larger steps and
    smaller windows trade a little fidelity for speed and are recorded in the run config."""
    import bm3d

    if image01.dtype.kind != "f" or image01.min() < 0 or image01.max() > 1:
        raise ValueError("bm3d_denoise expects a float image in [0, 1]")
    if sigma <= 0:
        return image01.astype(np.float32)
    profile = bm3d.BM3DProfile()
    profile.step_ht = profile.step_wiener = int(step)
    profile.search_window_ht = profile.search_window_wiener = int(search_window)
    out = bm3d.bm3d(image01.astype(np.float64), sigma_psd=float(sigma), profile=profile)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def estimate_noise_sigma(images: list[np.ndarray]) -> float:
    """Median wavelet-based noise estimate over development images (uint8 inputs)."""
    from skimage.restoration import estimate_sigma

    if not images:
        raise ValueError("need at least one image to estimate noise")
    values = [float(estimate_sigma(to_float01(img), channel_axis=None)) for img in images]
    return float(np.median(values))


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    if image.dtype != np.uint8:
        raise TypeError("CLAHE expects uint8 input")
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(image)


def normalize(image: np.ndarray) -> np.ndarray:
    """Final intensity normalisation: fixed linear map of uint8 to [0, 1] (no data statistics)."""
    return to_float01(image)


def preprocess_image(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Return the CLAHE-enhanced uint8 image (normalisation is applied at load time)."""
    resized = resize_pad(image, cfg.image_size)
    if cfg.denoise_method == "bm3d":
        resized = to_uint8(
            bm3d_denoise(to_float01(resized), cfg.sigma, cfg.bm3d_step, cfg.bm3d_search_window)
        )
    elif cfg.denoise_method != "none":
        raise ValueError(f"unknown denoise method {cfg.denoise_method!r}")
    return apply_clahe(resized, cfg.clahe_clip, cfg.clahe_grid)


def cache_key(content_sha256: str, cfg: PreprocessConfig) -> str:
    return sha256_json({"content": content_sha256, "config": asdict(cfg)})[:24]


def _init_worker() -> None:
    """One BLAS/OpenMP thread per worker process: many single-threaded BM3D workers keep the
    CPU busier than a few oversubscribed ones."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"


def _process_one(args: tuple[str, str, PreprocessConfig]) -> str:
    src, dst, cfg = args
    if not Path(dst).exists():
        write_png(dst, preprocess_image(read_grayscale(src), cfg))
    return dst


def preprocess_to_cache(
    items: list[tuple[str, str]],
    raw_dir: Path,
    cache_dir: Path,
    cfg: PreprocessConfig,
    n_jobs: int | None = None,
) -> dict[str, str]:
    """Preprocess (sample_sha256, relative_path) pairs; return sha256 -> cached path."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs, mapping = [], {}
    for sha, rel in items:
        dst = cache_dir / f"{cache_key(sha, cfg)}.png"
        mapping[sha] = str(dst)
        jobs.append((str(raw_dir / rel), str(dst), cfg))
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    if workers <= 1 or len(jobs) < 8:
        for job in jobs:
            _process_one(job)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            list(pool.map(_process_one, jobs, chunksize=8))
    return mapping

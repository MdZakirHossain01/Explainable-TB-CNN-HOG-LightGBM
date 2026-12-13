"""Exact (SHA-256) and perceptual (difference-hash) duplicate detection.

Near-duplicate policy: a candidate pair needs a 256-bit dHash Hamming distance of at most
``threshold`` bits AND a Pearson correlation of at least ``min_correlation`` between 32x32
thumbnails. The second test matters: radiographs share one anatomical template, so a hash alone
chains unrelated images into one giant group. Matching pairs are placed in the same duplicate group. Groups are the unit of splitting, so a duplicate pair can never
straddle train and test. Pairs are written to a review report; nothing is silently deleted.
Groups that mix labels are label conflicts and are excluded by default.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd


def dhash(gray: np.ndarray, hash_size: int = 16) -> int:
    """Difference hash (hash_size**2 bits, 256 by default) of a grayscale image."""
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


THUMB = 32


class DuplicateAuditError(ValueError):
    """Raised when duplicate grouping produces implausibly large groups."""


def thumbnail(gray: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm 32x32 thumbnail used to confirm hash candidates."""
    t = cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    norm = float(np.linalg.norm(t))
    return t / norm if norm > 0 else t


def hash_to_bits(hex_hash: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hex_hash), dtype=np.uint8))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_pairs(
    bits: np.ndarray,
    threshold: int,
    thumbs: np.ndarray | None = None,
    min_correlation: float = 0.98,
) -> tuple[list[tuple[int, int, int, float]], int]:
    """Vectorised search. Returns (confirmed pairs (i, j, hamming, r), number of hash candidates).

    A pair is a hash candidate when its bit vectors differ in <= ``threshold`` bits; it is
    confirmed when ``thumbs`` is None (hash-only mode) or thumbnail correlation >= min_correlation.
    """
    bits = np.asarray(bits, dtype=np.uint8)
    confirmed: list[tuple[int, int, int, float]] = []
    n_candidates = 0
    for i in range(len(bits) - 1):
        dist = np.count_nonzero(bits[i + 1 :] != bits[i], axis=1)
        cand = np.flatnonzero(dist <= threshold)
        if cand.size == 0:
            continue
        n_candidates += int(cand.size)
        js = i + 1 + cand
        if thumbs is None:
            corr = np.full(cand.size, np.nan)
            keep = np.ones(cand.size, dtype=bool)
        else:
            corr = thumbs[js] @ thumbs[i]
            keep = corr >= min_correlation
        confirmed.extend(
            (i, int(j), int(d), float(r))
            for j, d, r in zip(js[keep], dist[cand][keep], corr[keep])
        )
    return confirmed, n_candidates


def assign_duplicate_groups(
    manifest: pd.DataFrame,
    threshold: int,
    thumbnails: dict[str, np.ndarray] | None = None,
    min_correlation: float = 0.98,
    max_group_size: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``duplicate_group`` and ``label_conflict``; return (manifest, pair report).

    Without ``thumbnails`` only exact (SHA-256) duplicates are grouped and hash candidates are
    reported with kind ``near_unconfirmed`` but not merged."""
    df = manifest.reset_index(drop=True).copy()
    uf = _UnionFind(len(df))
    rows = []
    for _, idx in df.groupby("sha256").groups.items():
        idx = list(idx)
        for other in idx[1:]:
            uf.union(idx[0], other)
            rows.append((idx[0], other, "exact", 0))
    bits = np.stack([hash_to_bits(h) for h in df["dhash"]])
    thumbs = (
        None if thumbnails is None else np.stack([thumbnails[s] for s in df["sample_id"]])
    )
    pairs, n_candidates = near_duplicate_pairs(bits, threshold, thumbs, min_correlation)
    sha = df["sha256"].to_numpy()
    for i, j, dist, _corr in pairs:
        if sha[i] == sha[j]:
            continue
        if thumbs is None:
            rows.append((i, j, "near_unconfirmed", dist))
            continue
        uf.union(i, j)
        rows.append((i, j, "near", dist))
    roots = [uf.find(i) for i in range(len(df))]
    root_ids = {root: f"g{k:05d}" for k, root in enumerate(sorted(set(roots)))}
    df["duplicate_group"] = [root_ids[r] for r in roots]
    largest = int(df["duplicate_group"].value_counts().max())
    if largest > max_group_size:
        raise DuplicateAuditError(
            f"A duplicate group holds {largest} images (> {max_group_size}). Review "
            "manifests/duplicates.csv and tighten data.duplicates thresholds."
        )
    labels_per_group = df.groupby("duplicate_group")["label"].nunique()
    conflicted = set(labels_per_group[labels_per_group > 1].index)
    df["label_conflict"] = df["duplicate_group"].isin(conflicted)
    df.attrs["hash_candidates"] = n_candidates
    report = pd.DataFrame(
        [
            {
                "sample_id_a": df.at[i, "sample_id"],
                "sample_id_b": df.at[j, "sample_id"],
                "kind": kind,
                "hamming": dist,
                "label_a": int(df.at[i, "label"]),
                "label_b": int(df.at[j, "label"]),
                "duplicate_group": df.at[i, "duplicate_group"],
            }
            for i, j, kind, dist in rows
        ],
        columns=[
            "sample_id_a",
            "sample_id_b",
            "kind",
            "hamming",
            "label_a",
            "label_b",
            "duplicate_group",
        ],
    )
    return df, report

"""Dataset loading, auditing, caching, and duplicate/conflict removal."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from genregennie.config import (
    DEFAULT_FEATURES_CACHE,
    DURATION_SEC,
    SAMPLE_RATE,
    SUPPORTED_AUDIO_EXTENSIONS,
    get_feature_names,
)
from genregennie.features import (
    AudioValidationError,
    compute_file_sha256,
    extract_features,
)

logger = logging.getLogger(__name__)

NON_FEATURE_COLUMNS = frozenset({"filename", "sha256", "label", "length"})


@dataclass
class DatasetAudit:
    """Summary of dataset quality checks performed before model training."""

    source: str
    total_rows_seen: int
    failed_files: list[dict[str, str]]
    exact_duplicates_removed: int
    conflicting_label_rows_removed: int
    final_rows: int
    class_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deduplicate_by_key(
    df: pd.DataFrame,
    key_series: pd.Series,
    label_col: str,
    reason: str,
) -> tuple[pd.DataFrame, int, int]:
    """Remove same-label duplicates (keep first) and drop conflicting-label groups."""
    exact_removed = 0
    conflict_removed = 0
    keep_mask = pd.Series(True, index=df.index)

    grouped = df.groupby(key_series, sort=False, dropna=True)
    for _, idx_group in grouped.groups.items():
        if len(idx_group) <= 1:
            continue
        labels = df.loc[idx_group, label_col].unique()
        filenames = (
            df.loc[idx_group, "filename"].tolist()
            if "filename" in df.columns
            else idx_group.tolist()
        )
        if len(labels) > 1:
            logger.warning(
                "Dropping conflicting duplicate group (%s): %s labels=%s",
                reason,
                filenames,
                sorted(map(str, labels)),
            )
            keep_mask.loc[idx_group] = False
            conflict_removed += len(idx_group)
        else:
            drop_indices = idx_group[1:]
            logger.info(
                "Dropping %d exact duplicate(s) (%s): %s label=%s",
                len(drop_indices),
                reason,
                filenames,
                labels[0],
            )
            keep_mask.loc[drop_indices] = False
            exact_removed += len(drop_indices)

    return df.loc[keep_mask].copy(), exact_removed, conflict_removed


def deduplicate_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label",
    hash_col: str | None = "sha256",
    round_decimals: int = 6,
) -> tuple[pd.DataFrame, int, int]:
    """Deduplicate a feature table by file hash and rounded feature vector.

    - Same-label duplicates are collapsed (first row kept) to eliminate train/test leakage.
    - Conflicting-label duplicate groups are dropped entirely because ground truth is ambiguous.
    """
    working = df.copy()
    total_exact = 0
    total_conflict = 0

    if hash_col and hash_col in working.columns and working[hash_col].notna().any():
        working, ex, cf = _deduplicate_by_key(
            working, working[hash_col], label_col=label_col, reason=hash_col
        )
        total_exact += ex
        total_conflict += cf

    # Catch duplicates even when sha256 is absent (e.g., precomputed external CSVs).
    rounded = working[feature_cols].round(round_decimals).astype(str)
    sig_series = rounded.agg("|".join, axis=1)
    working, ex, cf = _deduplicate_by_key(
        working, sig_series, label_col=label_col, reason="feature_vector"
    )
    total_exact += ex
    total_conflict += cf

    return working.reset_index(drop=True), total_exact, total_conflict


def build_dataset_from_audio_dir(
    data_dir: str | Path,
    cache_path: str | Path | None = DEFAULT_FEATURES_CACHE,
    force_recompute: bool = False,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
) -> tuple[pd.DataFrame, list[str], DatasetAudit]:
    """Extract, audit, deduplicate, and cache features from a genre-organized folder."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}. "
            "Pass --data-dir pointing to the folder containing per-genre audio subdirectories."
        )

    feature_names = get_feature_names()
    cache = Path(cache_path) if cache_path else None
    if cache and cache.is_file() and not force_recompute:
        logger.info("Loading cached features from %s", cache)
        cached_df = pd.read_csv(cache)
        expected_cols = {"label", *feature_names}
        if expected_cols.issubset(cached_df.columns):
            clean_df, exact_rm, conflict_rm = deduplicate_dataframe(cached_df, feature_names)
            counts = clean_df["label"].value_counts().sort_index().to_dict()
            audit = DatasetAudit(
                source=str(cache),
                total_rows_seen=len(cached_df),
                failed_files=[],
                exact_duplicates_removed=exact_rm,
                conflicting_label_rows_removed=conflict_rm,
                final_rows=len(clean_df),
                class_counts={str(k): int(v) for k, v in counts.items()},
            )
            return clean_df, feature_names, audit
        logger.warning("Cache %s does not match current feature schema; recomputing.", cache)

    genre_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not genre_dirs:
        raise ValueError(f"No genre subdirectories found in {root}")

    rows: list[dict[str, Any]] = []
    failed_files: list[dict[str, str]] = []

    for genre_dir in genre_dirs:
        genre = genre_dir.name
        audio_files = sorted(
            p
            for p in genre_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        )
        for audio_path in tqdm(audio_files, desc=f"Extracting {genre}", unit="file"):
            rel_name = f"{genre}/{audio_path.name}"
            try:
                sha256 = compute_file_sha256(audio_path)
                feats = extract_features(audio_path, sr=sr, duration=duration)
            except (AudioValidationError, OSError) as exc:
                logger.warning("Skipping invalid file %s: %s", rel_name, exc)
                failed_files.append({"file": rel_name, "error": str(exc)})
                continue

            row: dict[str, Any] = {"filename": rel_name, "sha256": sha256, "label": genre}
            row.update(feats)
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No valid audio files could be extracted from {root}")

    raw_df = pd.DataFrame(rows)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(cache, index=False)
        logger.info("Saved extracted feature cache (%d rows) to %s", len(raw_df), cache)

    clean_df, exact_rm, conflict_rm = deduplicate_dataframe(raw_df, feature_names)
    counts = clean_df["label"].value_counts().sort_index().to_dict()
    audit = DatasetAudit(
        source=str(root),
        total_rows_seen=len(raw_df),
        failed_files=failed_files,
        exact_duplicates_removed=exact_rm,
        conflicting_label_rows_removed=conflict_rm,
        final_rows=len(clean_df),
        class_counts={str(k): int(v) for k, v in counts.items()},
    )
    return clean_df, feature_names, audit


def load_features_csv(
    csv_path: str | Path,
) -> tuple[pd.DataFrame, list[str], DatasetAudit]:
    """Load and deduplicate a pre-extracted feature CSV (must contain a ``label`` column)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Features CSV not found: {path}")

    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"CSV {path} is missing required 'label' column.")

    feature_cols = [
        col
        for col in df.columns
        if col not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        raise ValueError(f"CSV {path} contains no numeric feature columns.")

    # Drop rows with missing/non-finite feature values or labels explicitly.
    finite_mask = df["label"].notna() & np.all(
        np.isfinite(df[feature_cols].to_numpy(dtype=np.float64)), axis=1
    )
    dropped_invalid = int((~finite_mask).sum())
    if dropped_invalid:
        logger.warning("Dropping %d row(s) with NaN/Inf values from %s", dropped_invalid, path)
    valid_df = df.loc[finite_mask].copy()

    clean_df, exact_rm, conflict_rm = deduplicate_dataframe(valid_df, feature_cols)
    counts = clean_df["label"].value_counts().sort_index().to_dict()
    audit = DatasetAudit(
        source=str(path),
        total_rows_seen=len(df),
        failed_files=[{"file": "<csv_invalid_rows>", "error": f"{dropped_invalid} NaN/Inf rows"}]
        if dropped_invalid
        else [],
        exact_duplicates_removed=exact_rm,
        conflicting_label_rows_removed=conflict_rm,
        final_rows=len(clean_df),
        class_counts={str(k): int(v) for k, v in counts.items()},
    )
    return clean_df, feature_cols, audit

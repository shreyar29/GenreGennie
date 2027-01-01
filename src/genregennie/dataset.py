"""Dataset loading, auditing, parallel segment extraction, and track-level deduplication."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from genregennie.config import (
    DEFAULT_FEATURES_CACHE,
    DURATION_SEC,
    SAMPLE_RATE,
    SEGMENT_DURATION_SEC,
    SEGMENT_HOP_SEC,
    SUPPORTED_AUDIO_EXTENSIONS,
    get_feature_names,
)
from genregennie.features import (
    AudioValidationError,
    compute_file_sha256,
    extract_track_segments,
)

logger = logging.getLogger(__name__)

NON_FEATURE_COLUMNS = frozenset(
    {"track_id", "filename", "sha256", "segment_idx", "start_sec", "end_sec", "label", "length"}
)


@dataclass
class DatasetAudit:
    """Summary of dataset quality checks performed before model training."""

    source: str
    total_tracks_seen: int
    total_segments_seen: int
    failed_files: list[dict[str, str]]
    exact_duplicate_tracks_removed: int
    conflicting_label_tracks_removed: int
    duplicate_pairs: list[dict[str, Any]]
    final_tracks: int
    final_segments: int
    class_track_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deduplicate_tracks(
    df: pd.DataFrame,
    feature_cols: list[str],
    track_col: str = "track_id",
    label_col: str = "label",
    hash_col: str | None = "sha256",
    round_decimals: int = 5,
) -> tuple[pd.DataFrame, int, int, list[dict[str, Any]]]:
    """Deduplicate at the **track level** so no identical track leaks across CV folds."""
    if track_col not in df.columns:
        working = df.copy()
        working[track_col] = [f"row_{i}" for i in range(len(working))]
    else:
        working = df.copy()

    # Aggregate one signature row per track_id.
    agg_dict: dict[str, Any] = {label_col: "first"}
    if "filename" in working.columns:
        agg_dict["filename"] = "first"
    if hash_col and hash_col in working.columns:
        agg_dict[hash_col] = "first"
    track_meta = working.groupby(track_col, sort=False).agg(agg_dict)
    track_means = working.groupby(track_col, sort=False)[feature_cols].mean()

    drop_tracks: set[str] = set()
    exact_removed = 0
    conflict_removed = 0
    duplicate_pairs: list[dict[str, Any]] = []

    def _process_key(key_series: pd.Series, reason: str) -> None:
        nonlocal exact_removed, conflict_removed
        grouped = key_series.groupby(key_series, sort=False, dropna=True).groups
        for _, t_ids in grouped.items():
            active = [str(tid) for tid in t_ids if str(tid) not in drop_tracks]
            if len(active) <= 1:
                continue
            labels = sorted({str(track_meta.loc[tid, label_col]) for tid in active})
            names = [
                str(track_meta.loc[tid, "filename"]) if "filename" in track_meta.columns else tid
                for tid in active
            ]
            if len(labels) > 1:
                logger.warning(
                    "Dropping conflicting duplicate tracks (%s): %s labels=%s",
                    reason,
                    names,
                    labels,
                )
                drop_tracks.update(active)
                conflict_removed += len(active)
                duplicate_pairs.append(
                    {"reason": reason, "type": "conflict", "files": names, "labels": labels}
                )
            else:
                dups = active[1:]
                logger.info(
                    "Dropping %d exact duplicate track(s) (%s): %s label=%s",
                    len(dups),
                    reason,
                    names,
                    labels[0],
                )
                drop_tracks.update(dups)
                exact_removed += len(dups)
                duplicate_pairs.append(
                    {"reason": reason, "type": "exact", "files": names, "labels": labels}
                )

    if hash_col and hash_col in track_meta.columns and track_meta[hash_col].notna().any():
        _process_key(track_meta[hash_col], reason=hash_col)

    rounded = track_means.round(round_decimals).astype(str)
    sig_series = rounded.agg("|".join, axis=1)
    _process_key(sig_series, reason="feature_vector")

    clean_df = working.loc[~working[track_col].astype(str).isin(drop_tracks)].reset_index(drop=True)
    return clean_df, exact_removed, conflict_removed, duplicate_pairs


def _extract_single_track(
    audio_path: Path,
    genre: str,
    sr: int,
    duration: float,
    segment_duration: float,
    segment_hop: float,
) -> tuple[list[dict[str, Any]] | None, dict[str, str] | None]:
    rel_name = f"{genre}/{audio_path.name}"
    try:
        sha256 = compute_file_sha256(audio_path)
        segments = extract_track_segments(
            audio_path,
            sr=sr,
            duration=duration,
            segment_duration=segment_duration,
            segment_hop=segment_hop,
        )
    except (AudioValidationError, OSError) as exc:
        return None, {"file": rel_name, "error": str(exc)}

    rows: list[dict[str, Any]] = []
    for seg in segments:
        row: dict[str, Any] = {
            "track_id": rel_name,
            "filename": rel_name,
            "sha256": sha256,
            "label": genre,
        }
        row.update(seg)
        rows.append(row)
    return rows, None


def build_segment_dataset_from_audio_dir(
    data_dir: str | Path,
    cache_path: str | Path | None = DEFAULT_FEATURES_CACHE,
    force_recompute: bool = False,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
    segment_duration: float = SEGMENT_DURATION_SEC,
    segment_hop: float = SEGMENT_HOP_SEC,
    n_jobs: int = 6,
) -> tuple[pd.DataFrame, list[str], DatasetAudit]:
    """Extract, cache, audit, and track-deduplicate multi-segment features from audio."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}. "
            "Pass --data-dir pointing to the folder containing per-genre audio subdirectories."
        )

    feature_names = get_feature_names()
    cache = Path(cache_path) if cache_path else None
    failed_files: list[dict[str, str]] = []

    raw_df: pd.DataFrame | None = None
    if cache and cache.is_file() and not force_recompute:
        logger.info("Loading cached segment features from %s", cache)
        cached_df = pd.read_csv(cache)
        expected_cols = {"track_id", "label", *feature_names}
        if expected_cols.issubset(cached_df.columns):
            raw_df = cached_df
        else:
            logger.warning("Cache %s does not match current v2 schema; recomputing.", cache)

    if raw_df is None:
        genre_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        if not genre_dirs:
            raise ValueError(f"No genre subdirectories found in {root}")

        tasks: list[tuple[Path, str]] = []
        for genre_dir in genre_dirs:
            genre = genre_dir.name
            for audio_path in sorted(genre_dir.iterdir()):
                if audio_path.is_file() and audio_path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                    tasks.append((audio_path, genre))

        if not tasks:
            raise RuntimeError(f"No supported audio files found under {root}")

        logger.info(
            "Extracting %.1fs segments (hop %.1fs) from %d tracks using n_jobs=%d...",
            segment_duration,
            segment_hop,
            len(tasks),
            n_jobs,
        )
        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_extract_single_track)(
                audio_path, genre, sr, duration, segment_duration, segment_hop
            )
            for audio_path, genre in tqdm(tasks, desc="Extracting audio", unit="track")
        )

        all_rows: list[dict[str, Any]] = []
        for rows, err in results:
            if err is not None:
                logger.warning("Skipping invalid file %s: %s", err["file"], err["error"])
                failed_files.append(err)
            elif rows:
                all_rows.extend(rows)

        if not all_rows:
            raise RuntimeError(f"No valid audio files could be extracted from {root}")

        raw_df = pd.DataFrame(all_rows)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            raw_df.to_csv(cache, index=False)
            logger.info(
                "Saved segment feature cache (%d rows across %d tracks) to %s",
                len(raw_df),
                raw_df["track_id"].nunique(),
                cache,
            )

    total_tracks_seen = int(raw_df["track_id"].nunique())
    total_segments_seen = int(len(raw_df))

    clean_df, exact_rm, conflict_rm, dup_pairs = _deduplicate_tracks(raw_df, feature_names)
    track_labels = clean_df.groupby("track_id", sort=False)["label"].first()
    counts = track_labels.value_counts().sort_index().to_dict()

    audit = DatasetAudit(
        source=str(root if raw_df is not None else cache),
        total_tracks_seen=total_tracks_seen,
        total_segments_seen=total_segments_seen,
        failed_files=failed_files,
        exact_duplicate_tracks_removed=exact_rm,
        conflicting_label_tracks_removed=conflict_rm,
        duplicate_pairs=dup_pairs,
        final_tracks=int(clean_df["track_id"].nunique()),
        final_segments=int(len(clean_df)),
        class_track_counts={str(k): int(v) for k, v in counts.items()},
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

    if "track_id" not in df.columns:
        if "filename" in df.columns:
            df["track_id"] = df["filename"].astype(str)
        else:
            df["track_id"] = [f"row_{i}" for i in range(len(df))]

    finite_mask = df["label"].notna() & np.all(
        np.isfinite(df[feature_cols].to_numpy(dtype=np.float64)), axis=1
    )
    dropped_invalid = int((~finite_mask).sum())
    if dropped_invalid:
        logger.warning("Dropping %d row(s) with NaN/Inf values from %s", dropped_invalid, path)
    valid_df = df.loc[finite_mask].copy()

    total_tracks_seen = int(valid_df["track_id"].nunique())
    clean_df, exact_rm, conflict_rm, dup_pairs = _deduplicate_tracks(valid_df, feature_cols)
    track_labels = clean_df.groupby("track_id", sort=False)["label"].first()
    counts = track_labels.value_counts().sort_index().to_dict()

    audit = DatasetAudit(
        source=str(path),
        total_tracks_seen=total_tracks_seen,
        total_segments_seen=len(df),
        failed_files=[{"file": "<csv_invalid_rows>", "error": f"{dropped_invalid} NaN/Inf rows"}]
        if dropped_invalid
        else [],
        exact_duplicate_tracks_removed=exact_rm,
        conflicting_label_tracks_removed=conflict_rm,
        duplicate_pairs=dup_pairs,
        final_tracks=int(clean_df["track_id"].nunique()),
        final_segments=int(len(clean_df)),
        class_track_counts={str(k): int(v) for k, v in counts.items()},
    )
    return clean_df, feature_cols, audit

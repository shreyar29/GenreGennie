"""Unit tests for v2 track-level deduplication, auditing, and CSV loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from genregennie.dataset import _deduplicate_tracks, load_features_csv


def test_deduplicate_tracks_removes_exact_and_conflicting_duplicates() -> None:
    df = pd.DataFrame(
        [
            {
                "track_id": "t1",
                "filename": "a.wav",
                "sha256": "h1",
                "f1": 1.0,
                "f2": 2.0,
                "label": "rock",
            },
            {
                "track_id": "t1",
                "filename": "a.wav",
                "sha256": "h1",
                "f1": 1.1,
                "f2": 2.1,
                "label": "rock",
            },
            {
                "track_id": "t2",
                "filename": "a_dup.wav",
                "sha256": "h1",
                "f1": 1.0,
                "f2": 2.0,
                "label": "rock",
            },
            {
                "track_id": "t3",
                "filename": "x.wav",
                "sha256": "h2",
                "f1": 5.0,
                "f2": 6.0,
                "label": "metal",
            },
            {
                "track_id": "t4",
                "filename": "y.wav",
                "sha256": "h2",
                "f1": 5.0,
                "f2": 6.0,
                "label": "rock",
            },
            {
                "track_id": "t5",
                "filename": "z.wav",
                "sha256": "h3",
                "f1": 9.0,
                "f2": 8.0,
                "label": "jazz",
            },
        ]
    )

    clean, exact_removed, conflict_removed, pairs = _deduplicate_tracks(df, ["f1", "f2"])
    assert exact_removed == 1
    assert conflict_removed == 2
    assert set(clean["track_id"]) == {"t1", "t5"}
    assert len(pairs) == 2


def test_load_features_csv_drops_nan_and_deduplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "features.csv"
    df = pd.DataFrame(
        [
            {"filename": "b1.wav", "length": 100, "f1": 1.0, "f2": 0.5, "label": "blues"},
            {"filename": "b2.wav", "length": 100, "f1": 1.0, "f2": 0.5, "label": "blues"},
            {"filename": "bad.wav", "length": 100, "f1": np.nan, "f2": 0.2, "label": "jazz"},
            {"filename": "j1.wav", "length": 100, "f1": 2.0, "f2": 1.5, "label": "jazz"},
        ]
    )
    df.to_csv(csv_path, index=False)

    clean, feature_cols, audit = load_features_csv(csv_path)
    assert feature_cols == ["f1", "f2"]
    assert audit.total_tracks_seen == 3
    assert audit.exact_duplicate_tracks_removed == 1
    assert audit.conflicting_label_tracks_removed == 0
    assert audit.final_tracks == 2
    assert len(audit.failed_files) == 1
    assert list(clean["label"]) == ["blues", "jazz"]


def test_load_features_csv_missing_label_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame([{"f1": 1.0, "f2": 2.0}]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="label"):
        load_features_csv(csv_path)

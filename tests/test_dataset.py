"""Unit tests for dataset auditing, deduplication, and CSV loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from genregennie.dataset import deduplicate_dataframe, load_features_csv


def test_deduplicate_removes_exact_and_conflicting_duplicates() -> None:
    df = pd.DataFrame(
        [
            {"filename": "a.wav", "sha256": "h1", "f1": 1.0, "f2": 2.0, "label": "rock"},
            {"filename": "a_dup.wav", "sha256": "h1", "f1": 1.0, "f2": 2.0, "label": "rock"},
            {"filename": "x.wav", "sha256": "h2", "f1": 5.0, "f2": 6.0, "label": "metal"},
            {"filename": "y.wav", "sha256": "h2", "f1": 5.0, "f2": 6.0, "label": "rock"},
            {"filename": "z.wav", "sha256": "h3", "f1": 9.0, "f2": 8.0, "label": "jazz"},
            {"filename": "z_vec.wav", "sha256": "h4", "f1": 9.0, "f2": 8.0, "label": "jazz"},
        ]
    )

    clean, exact_removed, conflict_removed = deduplicate_dataframe(df, ["f1", "f2"])
    assert exact_removed == 2
    assert conflict_removed == 2
    assert len(clean) == 2
    assert set(clean["label"]) == {"rock", "jazz"}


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
    assert audit.total_rows_seen == 4
    assert audit.exact_duplicates_removed == 1
    assert audit.conflicting_label_rows_removed == 0
    assert audit.final_rows == 2
    assert len(audit.failed_files) == 1
    assert list(clean["label"]) == ["blues", "jazz"]


def test_load_features_csv_missing_label_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame([{"f1": 1.0, "f2": 2.0}]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="label"):
        load_features_csv(csv_path)

"""End-to-end tests for v2 StratifiedGroupKFold training, bundles, and soft-voting prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from genregennie.config import FEATURE_SET_NAME, SAMPLE_RATE, get_feature_names
from genregennie.dataset import DatasetAudit
from genregennie.predict import clear_model_cache, load_model_bundle, main, predict_from_signal
from genregennie.train import train_and_evaluate


def _make_synthetic_segment_df(
    tracks_per_class: int = 8,
    segs_per_track: int = 3,
) -> tuple[pd.DataFrame, list[str], DatasetAudit]:
    rng = np.random.default_rng(42)
    feature_cols = get_feature_names()
    classes = ["blues", "classical", "metal"]
    rows = []
    for cls_idx, label in enumerate(classes):
        mean_shift = cls_idx * 3.0
        for t_idx in range(tracks_per_class):
            track_id = f"{label}/{label}.{t_idx:05d}.wav"
            X = rng.normal(loc=mean_shift, scale=0.8, size=(segs_per_track, len(feature_cols)))
            for s_idx, row_vals in enumerate(X):
                record = {col: float(val) for col, val in zip(feature_cols, row_vals, strict=True)}
                record["track_id"] = track_id
                record["label"] = label
                record["segment_idx"] = s_idx
                rows.append(record)
    df = pd.DataFrame(rows)
    audit = DatasetAudit(
        source="synthetic",
        total_tracks_seen=tracks_per_class * len(classes),
        total_segments_seen=len(df),
        failed_files=[],
        exact_duplicate_tracks_removed=0,
        conflicting_label_tracks_removed=0,
        duplicate_pairs=[],
        final_tracks=tracks_per_class * len(classes),
        final_segments=len(df),
        class_track_counts={cls: tracks_per_class for cls in classes},
    )
    return df, feature_cols, audit


def test_train_save_and_load_v2_bundle(tmp_path: Path) -> None:
    df, feature_cols, audit = _make_synthetic_segment_df()
    model_path = tmp_path / "models" / "genre_classifier.joblib"
    reports_dir = tmp_path / "reports"

    metrics = train_and_evaluate(
        df=df,
        feature_cols=feature_cols,
        audit=audit,
        feature_set_name=FEATURE_SET_NAME,
        model_out=model_path,
        reports_dir=reports_dir,
        cv_folds=3,
        model_names=["random_forest", "svc_rbf"],
        include_ensemble=False,
    )

    assert model_path.is_file()
    assert (reports_dir / "metrics.json").is_file()
    assert (reports_dir / "confusion_matrix.png").is_file()
    assert (reports_dir / "model_comparison.png").is_file()
    assert (reports_dir / "per_class_f1.png").is_file()
    assert metrics["cv_strategy"] == "StratifiedGroupKFold"
    assert metrics["oof_accuracy"] >= 0.9
    assert metrics["oof_top3_accuracy"] == 1.0

    parsed = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 2
    assert len(parsed["classes"]) == 3

    clear_model_cache()
    bundle = load_model_bundle(model_path)
    assert bundle["feature_names"] == feature_cols
    assert bundle["audio_config"]["feature_set"] == FEATURE_SET_NAME
    assert "genres" in bundle["genre_profiles"]


def test_legacy_unbundled_model_rejected(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy.pkl"
    joblib.dump({"not_a_bundle": True}, legacy_path)
    clear_model_cache()
    with pytest.raises(ValueError, match="missing keys"):
        load_model_bundle(legacy_path)


def test_predict_from_signal_returns_segments_and_summary(tmp_path: Path) -> None:
    pytest.importorskip("librosa")
    df, feature_cols, audit = _make_synthetic_segment_df(tracks_per_class=6, segs_per_track=2)
    model_path = tmp_path / "model.joblib"
    train_and_evaluate(
        df=df,
        feature_cols=feature_cols,
        audit=audit,
        feature_set_name=FEATURE_SET_NAME,
        model_out=model_path,
        reports_dir=tmp_path / "reports",
        cv_folds=3,
        model_names=["random_forest"],
        include_ensemble=False,
    )
    clear_model_cache()
    y = (0.4 * np.sin(2 * np.pi * 440 * np.linspace(0, 6.5, int(SAMPLE_RATE * 6.5)))).astype(
        np.float32
    )
    result = predict_from_signal(y, sr=SAMPLE_RATE, model_path=model_path, top_k=2)
    assert result.genre in {"blues", "classical", "metal"}
    assert result.segment_count == 2
    assert len(result.segments) == 2
    assert "tempo_bpm" in result.audio_summary
    assert 0.0 <= result.entropy_normalized <= 1.0
    assert pytest.approx(sum(result.probabilities.values()), abs=1e-6) == 1.0

    rc = main([str(tmp_path / "nonexistent.wav"), "--model", str(model_path)])
    assert rc == 1

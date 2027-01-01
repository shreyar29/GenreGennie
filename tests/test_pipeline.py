"""End-to-end tests for model training, bundle validation, and prediction."""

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


def _make_synthetic_df(n_per_class: int = 12) -> tuple[pd.DataFrame, list[str], DatasetAudit]:
    rng = np.random.default_rng(42)
    feature_cols = get_feature_names()
    classes = ["blues", "classical", "metal"]
    rows = []
    for cls_idx, label in enumerate(classes):
        mean_shift = cls_idx * 3.0
        X = rng.normal(loc=mean_shift, scale=0.8, size=(n_per_class, len(feature_cols)))
        for row_vals in X:
            record = {col: float(val) for col, val in zip(feature_cols, row_vals, strict=True)}
            record["label"] = label
            rows.append(record)
    df = pd.DataFrame(rows)
    audit = DatasetAudit(
        source="synthetic",
        total_rows_seen=len(df),
        failed_files=[],
        exact_duplicates_removed=0,
        conflicting_label_rows_removed=0,
        final_rows=len(df),
        class_counts={cls: n_per_class for cls in classes},
    )
    return df, feature_cols, audit


def test_train_save_and_load_bundle(tmp_path: Path) -> None:
    df, feature_cols, audit = _make_synthetic_df()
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
    )

    assert model_path.is_file()
    assert (reports_dir / "metrics.json").is_file()
    assert (reports_dir / "confusion_matrix.png").is_file()
    assert (reports_dir / "model_comparison.png").is_file()
    assert metrics["oof_accuracy"] >= 0.9

    parsed = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    assert parsed["best_model"] in {"random_forest", "svc_rbf"}
    assert len(parsed["classes"]) == 3

    clear_model_cache()
    bundle = load_model_bundle(model_path)
    assert bundle["feature_names"] == feature_cols
    assert bundle["audio_config"]["feature_set"] == FEATURE_SET_NAME


def test_legacy_unbundled_model_rejected(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy.pkl"
    joblib.dump({"not_a_bundle": True}, legacy_path)
    clear_model_cache()
    with pytest.raises(ValueError, match="missing keys"):
        load_model_bundle(legacy_path)


def test_predict_rejects_mismatched_feature_set(tmp_path: Path) -> None:
    df, feature_cols, audit = _make_synthetic_df(n_per_class=6)
    model_path = tmp_path / "csv_model.joblib"
    train_and_evaluate(
        df=df,
        feature_cols=feature_cols,
        audit=audit,
        feature_set_name="csv:external_schema",
        model_out=model_path,
        reports_dir=tmp_path / "reports",
        cv_folds=3,
        model_names=["random_forest"],
    )
    clear_model_cache()
    y = (0.3 * np.sin(2 * np.pi * 220 * np.linspace(0, 1.0, SAMPLE_RATE))).astype(np.float32)
    with pytest.raises(ValueError, match="feature_set"):
        predict_from_signal(y, sr=SAMPLE_RATE, model_path=model_path)


def test_predict_from_signal_and_cli_error_exit(tmp_path: Path) -> None:
    pytest.importorskip("librosa")
    df, feature_cols, audit = _make_synthetic_df(n_per_class=8)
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
    )
    clear_model_cache()
    y = (0.4 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.5, int(SAMPLE_RATE * 1.5)))).astype(
        np.float32
    )
    result = predict_from_signal(y, sr=SAMPLE_RATE, model_path=model_path, top_k=2)
    assert result.genre in {"blues", "classical", "metal"}
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.top_k) == 2
    assert pytest.approx(sum(result.probabilities.values()), abs=1e-6) == 1.0

    # CLI returns non-zero when file is missing.
    rc = main([str(tmp_path / "nonexistent.wav"), "--model", str(model_path)])
    assert rc == 1

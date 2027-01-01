"""Model training, cross-validation benchmarking, reporting, and artifact saving."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from genregennie.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_FEATURES_CACHE,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORTS_DIR,
    DURATION_SEC,
    FEATURE_SET_NAME,
    MODEL_SCHEMA_VERSION,
    N_MFCC,
    RANDOM_STATE,
    SAMPLE_RATE,
)
from genregennie.dataset import (
    DatasetAudit,
    build_dataset_from_audio_dir,
    load_features_csv,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return candidate scikit-learn pipelines to benchmark via stratified CV."""
    return {
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "extra_trees": Pipeline(
            [
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "svc_rbf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=5.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.05,
                        max_depth=8,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }


def _collect_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import librosa  # type: ignore[import-untyped]

        versions["librosa"] = librosa.__version__
    except ImportError:
        versions["librosa"] = "not-installed"
    return versions


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Save a normalized confusion matrix heatmap with raw counts annotated."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros(cm.shape, dtype=np.float64),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (row-normalized)", fontsize=10)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted genre",
        ylabel="True genre",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.55 else "#1f2937"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=7.5,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    benchmark_results: dict[str, dict[str, float]],
    best_model_name: str,
    output_path: Path,
) -> None:
    """Save a horizontal bar chart comparing candidate models by CV Macro-F1."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        benchmark_results.items(),
        key=lambda item: item[1]["cv_f1_macro_mean"],
    )
    names = [name for name, _ in ordered]
    means = [metrics["cv_f1_macro_mean"] for _, metrics in ordered]
    stds = [metrics["cv_f1_macro_std"] for _, metrics in ordered]
    colors = ["#2563eb" if name == best_model_name else "#94a3b8" for name in names]

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    bars = ax.barh(names, means, xerr=stds, color=colors, capsize=4, edgecolor="none")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Cross-validated Macro-F1 (mean ± std)")
    ax.set_title("Model Comparison (Stratified K-Fold CV)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, mean, std in zip(bars, means, stds, strict=True):
        ax.text(
            min(mean + std + 0.015, 0.98),
            bar.get_y() + bar.get_height() / 2,
            f"{mean:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    df: pd.DataFrame,
    feature_cols: list[str],
    audit: DatasetAudit,
    feature_set_name: str = FEATURE_SET_NAME,
    model_out: Path = DEFAULT_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    cv_folds: int = 5,
    model_names: list[str] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Benchmark candidate pipelines, save best versioned model bundle, and write reports."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()
    classes = sorted(np.unique(y).tolist())

    if len(classes) < 2:
        raise ValueError(f"Training requires at least 2 classes; got {classes}.")

    min_class_count = int(pd.Series(y).value_counts().min())
    effective_folds = min(cv_folds, min_class_count)
    if effective_folds < 2:
        raise ValueError(
            f"Smallest class has only {min_class_count} sample(s); cannot run cross-validation."
        )

    candidates = build_candidate_models(random_state=random_state)
    if model_names:
        unknown = [m for m in model_names if m not in candidates]
        if unknown:
            raise ValueError(f"Unknown model(s): {unknown}. Choices: {sorted(candidates)}")
        candidates = {name: candidates[name] for name in model_names}

    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    benchmark: dict[str, dict[str, float]] = {}

    for name, pipeline in candidates.items():
        logger.info("Evaluating model '%s' with %d-fold stratified CV...", name, effective_folds)
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
            error_score="raise",
        )
        benchmark[name] = {
            "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
            "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
            "cv_f1_macro_mean": float(np.mean(scores["test_f1_macro"])),
            "cv_f1_macro_std": float(np.std(scores["test_f1_macro"])),
        }
        logger.info(
            "  %s -> accuracy=%.4f ± %.4f | macro_f1=%.4f ± %.4f",
            name,
            benchmark[name]["cv_accuracy_mean"],
            benchmark[name]["cv_accuracy_std"],
            benchmark[name]["cv_f1_macro_mean"],
            benchmark[name]["cv_f1_macro_std"],
        )

    best_name = max(
        benchmark.keys(),
        key=lambda n: (benchmark[n]["cv_f1_macro_mean"], benchmark[n]["cv_accuracy_mean"]),
    )
    best_pipeline = candidates[best_name]
    logger.info("Selected best model: %s", best_name)

    # Strictly unbiased out-of-fold predictions across the full deduplicated dataset.
    oof_preds = cross_val_predict(best_pipeline, X, y, cv=cv, n_jobs=1)
    oof_accuracy = float(accuracy_score(y, oof_preds))
    oof_macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    report_dict = classification_report(
        y, oof_preds, labels=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, oof_preds, labels=classes)

    # Refit winner on all clean deduplicated data for inference.
    best_pipeline.fit(X, y)

    trained_at = datetime.now(timezone.utc).isoformat()
    versions = _collect_versions()
    metrics_payload: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "trained_at": trained_at,
        "feature_set": feature_set_name,
        "n_features": len(feature_cols),
        "cv_folds": effective_folds,
        "random_state": random_state,
        "best_model": best_name,
        "oof_accuracy": oof_accuracy,
        "oof_macro_f1": oof_macro_f1,
        "benchmark": benchmark,
        "classification_report": report_dict,
        "classes": classes,
        "dataset_audit": audit.to_dict(),
        "versions": versions,
    }

    bundle: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_name": best_name,
        "pipeline": best_pipeline,
        "feature_names": feature_cols,
        "classes": list(best_pipeline.classes_),
        "audio_config": {
            "feature_set": feature_set_name,
            "sample_rate": SAMPLE_RATE,
            "duration_sec": DURATION_SEC,
            "n_mfcc": N_MFCC,
        },
        "metrics": {
            "oof_accuracy": oof_accuracy,
            "oof_macro_f1": oof_macro_f1,
            "cv_folds": effective_folds,
            "cv_accuracy_mean": benchmark[best_name]["cv_accuracy_mean"],
            "cv_accuracy_std": benchmark[best_name]["cv_accuracy_std"],
            "cv_f1_macro_mean": benchmark[best_name]["cv_f1_macro_mean"],
            "cv_f1_macro_std": benchmark[best_name]["cv_f1_macro_std"],
        },
        "versions": versions,
        "trained_at": trained_at,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out)
    logger.info("Saved model bundle to %s", model_out)

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    plot_confusion_matrix(
        cm,
        classes,
        reports_dir / "confusion_matrix.png",
        title=(
            f"GenreGennie Confusion Matrix — {best_name} "
            f"(OOF Acc: {oof_accuracy:.1%}, Macro-F1: {oof_macro_f1:.3f})"
        ),
    )
    plot_model_comparison(benchmark, best_name, reports_dir / "model_comparison.png")
    logger.info("Saved evaluation reports to %s", reports_dir)

    return metrics_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, benchmark, and evaluate GenreGennie music genre classifiers."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to genre-organized audio directory (default: %(default)s).",
    )
    source.add_argument(
        "--features-csv",
        type=Path,
        default=None,
        help="Train from a pre-extracted features CSV instead of scanning audio files.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=DEFAULT_FEATURES_CACHE,
        help="CSV path to cache extracted audio features (default: %(default)s).",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore cached features CSV and re-extract from audio files.",
    )
    parser.add_argument(
        "--feature-set-name",
        type=str,
        default=None,
        help="Override feature_set tag when training from an external --features-csv.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the serialized model bundle (default: %(default)s).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Output directory for metrics JSON and plots (default: %(default)s).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds (default: %(default)s).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of candidate models to benchmark.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    if args.features_csv is not None:
        df, feature_cols, audit = load_features_csv(args.features_csv)
        feature_set_name = args.feature_set_name or f"csv:{args.features_csv.stem}"
    else:
        df, feature_cols, audit = build_dataset_from_audio_dir(
            data_dir=args.data_dir,
            cache_path=args.cache_path,
            force_recompute=args.force_recompute,
        )
        feature_set_name = FEATURE_SET_NAME

    logger.info(
        "Dataset audit: seen=%d | failed=%d | exact_dupes_removed=%d | "
        "conflict_rows_removed=%d | final=%d",
        audit.total_rows_seen,
        len(audit.failed_files),
        audit.exact_duplicates_removed,
        audit.conflicting_label_rows_removed,
        audit.final_rows,
    )

    metrics = train_and_evaluate(
        df=df,
        feature_cols=feature_cols,
        audit=audit,
        feature_set_name=feature_set_name,
        model_out=args.model_out,
        reports_dir=args.reports_dir,
        cv_folds=args.cv_folds,
        model_names=args.models,
    )
    print(
        f"Best model: {metrics['best_model']} | "
        f"OOF accuracy: {metrics['oof_accuracy']:.2%} | "
        f"OOF macro-F1: {metrics['oof_macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

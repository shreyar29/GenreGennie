"""v2 model training, StratifiedGroupKFold CV, soft-voting ensemble, and dark-studio reports."""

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
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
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
    FINGERPRINT_TRAITS,
    MODEL_SCHEMA_VERSION,
    N_MFCC,
    RANDOM_STATE,
    SAMPLE_RATE,
    SEGMENT_DURATION_SEC,
    SEGMENT_HOP_SEC,
    V1_BASELINE_METRICS,
)
from genregennie.dataset import (
    DatasetAudit,
    build_segment_dataset_from_audio_dir,
    load_features_csv,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

# Dark-studio plot theme matching .streamlit/config.toml
BG_COLOR = "#131A2A"
GRID_COLOR = "#26324A"
TEXT_COLOR = "#F1F5F9"
MUTED_COLOR = "#94A3B8"
ACCENT_COLOR = "#6366F1"
ACCENT_ALT = "#22D3EE"


def _apply_dark_style(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return diverse candidate pipelines to benchmark via StratifiedGroupKFold."""
    return {
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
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
                        C=8.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "mlp_neural_net": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(256, 128),
                        activation="relu",
                        alpha=0.35,
                        learning_rate_init=1e-3,
                        batch_size=64,
                        max_iter=90,
                        early_stopping=False,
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
                        max_iter=350,
                        learning_rate=0.05,
                        max_depth=8,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }


def build_soft_voting_ensemble(random_state: int = RANDOM_STATE) -> VotingClassifier:
    """Build a diverse soft-voting ensemble combining RBF SVC, MLP, and ExtraTrees."""
    return VotingClassifier(
        estimators=[
            (
                "svc_rbf",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            SVC(
                                C=8.0,
                                gamma="scale",
                                probability=True,
                                class_weight="balanced",
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "mlp_neural_net",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            MLPClassifier(
                                hidden_layer_sizes=(256, 128),
                                activation="relu",
                                alpha=0.35,
                                learning_rate_init=1e-3,
                                batch_size=64,
                                max_iter=90,
                                early_stopping=False,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "extra_trees",
                Pipeline(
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
            ),
        ],
        voting="soft",
        weights=[2, 2, 1],
        n_jobs=1,
    )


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


def _compute_topk_accuracy(y_true_idx: np.ndarray, probs: np.ndarray, k: int) -> float:
    eff_k = min(k, probs.shape[1])
    top_indices = np.argsort(probs, axis=1)[:, -eff_k:]
    hits = [y_true_idx[i] in top_indices[i] for i in range(len(y_true_idx))]
    return float(np.mean(hits))


def _evaluate_model_group_cv(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    classes: list[str],
    cv: StratifiedGroupKFold,
) -> dict[str, Any]:
    """Run strictly leakage-free StratifiedGroupKFold CV and aggregate to track level."""
    n_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)

    fold_track_accs: list[float] = []
    fold_track_f1s: list[float] = []

    for train_idx, val_idx in cv.split(X, y, groups):
        model = sklearn.base.clone(estimator)
        model.fit(X[train_idx], y[train_idx])
        probs_raw = model.predict_proba(X[val_idx])
        model_classes = [str(c) for c in model.classes_]
        aligned = np.zeros((len(val_idx), n_classes), dtype=np.float64)
        for col_i, cls in enumerate(model_classes):
            aligned[:, class_to_idx[cls]] = probs_raw[:, col_i]
        oof_probs[val_idx] = aligned

        # Fold track-level metrics
        val_df = pd.DataFrame(aligned, columns=classes)
        val_df["track_id"] = groups[val_idx]
        val_df["label"] = y[val_idx]
        t_probs = val_df.groupby("track_id", sort=False)[classes].mean()
        t_labels = val_df.groupby("track_id", sort=False)["label"].first().to_numpy()
        t_preds = np.array([classes[i] for i in np.argmax(t_probs.to_numpy(), axis=1)])
        fold_track_accs.append(float(accuracy_score(t_labels, t_preds)))
        fold_track_f1s.append(float(f1_score(t_labels, t_preds, average="macro", zero_division=0)))

    # Segment-level metrics
    seg_preds = np.array([classes[i] for i in np.argmax(oof_probs, axis=1)])
    seg_acc = float(accuracy_score(y, seg_preds))
    seg_f1 = float(f1_score(y, seg_preds, average="macro", zero_division=0))

    # Full track-level aggregated out-of-fold metrics
    full_df = pd.DataFrame(oof_probs, columns=classes)
    full_df["track_id"] = groups
    full_df["label"] = y
    track_probs_df = full_df.groupby("track_id", sort=False)[classes].mean()
    track_probs = track_probs_df.to_numpy()
    track_labels = full_df.groupby("track_id", sort=False)["label"].first().to_numpy()
    track_preds = np.array([classes[i] for i in np.argmax(track_probs, axis=1)])
    track_label_idx = np.array([class_to_idx[lbl] for lbl in track_labels])

    probs_clipped = np.clip(track_probs, 1e-7, 1.0)
    probs_clipped = probs_clipped / probs_clipped.sum(axis=1, keepdims=True)
    return {
        "cv_track_accuracy_mean": float(np.mean(fold_track_accs)),
        "cv_track_accuracy_std": float(np.std(fold_track_accs)),
        "cv_track_f1_macro_mean": float(np.mean(fold_track_f1s)),
        "cv_track_f1_macro_std": float(np.std(fold_track_f1s)),
        "oof_track_accuracy": float(accuracy_score(track_labels, track_preds)),
        "oof_track_macro_f1": float(f1_score(track_labels, track_preds, average="macro")),
        "oof_track_top2_accuracy": _compute_topk_accuracy(track_label_idx, track_probs, 2),
        "oof_track_top3_accuracy": _compute_topk_accuracy(track_label_idx, track_probs, 3),
        "oof_track_log_loss": float(log_loss(track_labels, probs_clipped, labels=classes)),
        "oof_segment_accuracy": seg_acc,
        "oof_segment_macro_f1": seg_f1,
        "_track_labels": track_labels,
        "_track_preds": track_preds,
    }


def _compute_genre_profiles(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Compute normalized per-genre acoustic fingerprint averages for the Streamlit radar chart."""
    available = [(col, label) for col, label in FINGERPRINT_TRAITS if col in feature_cols]
    if not available:
        return {}

    cols = [col for col, _ in available]
    track_df = df.groupby("track_id", sort=False).agg(
        {"label": "first", **{col: "median" if col == "tempo_bpm" else "mean" for col in cols}}
    )
    bounds: dict[str, dict[str, float]] = {}
    for col in cols:
        p05 = float(np.percentile(track_df[col], 5))
        p95 = float(np.percentile(track_df[col], 95))
        bounds[col] = {"min": p05, "max": max(p95, p05 + 1e-6)}

    genres: dict[str, dict[str, float]] = {}
    for genre, grp in track_df.groupby("label", sort=True):
        genres[str(genre)] = {col: float(grp[col].mean()) for col in cols}

    return {
        "traits": [{"key": col, "label": label} for col, label in available],
        "bounds": bounds,
        "genres": genres,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros(cm.shape, dtype=np.float64),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    _apply_dark_style(fig, ax)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="magma", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (row-normalized)", fontsize=10, color=TEXT_COLOR)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_COLOR)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=[c.capitalize() for c in classes],
        yticklabels=[c.capitalize() for c in classes],
        xlabel="Predicted Genre",
        ylabel="True Genre",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100
            color = "#0B0F19" if cm_norm[i, j] > 0.65 else TEXT_COLOR
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=7.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_model_comparison(
    benchmark_results: dict[str, dict[str, float]],
    best_model_name: str,
    output_path: Path,
    v1_macro_f1: float | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        benchmark_results.items(),
        key=lambda item: item[1]["oof_track_macro_f1"],
    )
    names = [name for name, _ in ordered]
    scores = [metrics["oof_track_macro_f1"] for _, metrics in ordered]
    stds = [metrics["cv_track_f1_macro_std"] for _, metrics in ordered]
    colors = [ACCENT_COLOR if name == best_model_name else "#334155" for name in names]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    _apply_dark_style(fig, ax)
    bars = ax.barh(
        names, scores, xerr=stds, color=colors, capsize=4, edgecolor="none", ecolor=MUTED_COLOR
    )
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Track-Level Out-of-Fold Macro-F1 (StratifiedGroupKFold)")
    ax.set_title("Model Benchmark — Multi-Segment Track Aggregation")
    ax.grid(axis="x", linestyle="--", color=GRID_COLOR, alpha=0.8)
    ax.set_axisbelow(True)

    if v1_macro_f1 is not None:
        ax.axvline(
            v1_macro_f1,
            color=ACCENT_ALT,
            linestyle="--",
            linewidth=1.6,
            label=f"v1 Baseline ({v1_macro_f1:.3f})",
        )
        ax.legend(
            loc="lower right", facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR
        )

    for bar, score, std in zip(bars, scores, stds, strict=True):
        ax.text(
            min(score + std + 0.008, 0.985),
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_per_class_f1(
    report_dict: dict[str, Any],
    classes: list[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(
        [(cls, float(report_dict[cls]["f1-score"])) for cls in classes],
        key=lambda x: x[1],
    )
    labels = [c.capitalize() for c, _ in items]
    scores = [s for _, s in items]
    colors = [ACCENT_ALT if s >= 0.85 else ACCENT_COLOR if s >= 0.72 else "#F59E0B" for s in scores]

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    _apply_dark_style(fig, ax)
    bars = ax.barh(labels, scores, color=colors, edgecolor="none")
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Out-of-Fold F1 Score")
    ax.set_title("Per-Genre Classification Performance (F1)")
    ax.grid(axis="x", linestyle="--", color=GRID_COLOR, alpha=0.8)
    ax.set_axisbelow(True)

    for bar, score in zip(bars, scores, strict=True):
        ax.text(
            min(score + 0.015, 0.99),
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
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
    include_ensemble: bool = True,
    random_state: int = RANDOM_STATE,
    segment_duration: float = SEGMENT_DURATION_SEC,
    segment_hop: float = SEGMENT_HOP_SEC,
) -> dict[str, Any]:
    """Benchmark models with StratifiedGroupKFold, save v2 bundle, and write dark reports."""
    if "track_id" not in df.columns:
        df = df.copy()
        df["track_id"] = [f"row_{i}" for i in range(len(df))]

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()
    groups = df["track_id"].astype(str).to_numpy()
    classes = sorted(np.unique(y).tolist())

    if len(classes) < 2:
        raise ValueError(f"Training requires at least 2 classes; got {classes}.")

    track_counts = df.groupby("track_id", sort=False)["label"].first().value_counts()
    effective_folds = min(cv_folds, int(track_counts.min()))
    if effective_folds < 2:
        raise ValueError("Smallest class has fewer than 2 unique tracks; cannot run GroupKFold.")

    candidates: dict[str, Any] = build_candidate_models(random_state=random_state)
    if include_ensemble:
        candidates["ensemble_soft_vote"] = build_soft_voting_ensemble(random_state=random_state)

    if model_names:
        unknown = [m for m in model_names if m not in candidates]
        if unknown:
            raise ValueError(f"Unknown model(s): {unknown}. Choices: {sorted(candidates)}")
        candidates = {name: candidates[name] for name in model_names}

    cv = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    benchmark: dict[str, dict[str, float]] = {}
    oof_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, estimator in candidates.items():
        logger.info("Evaluating '%s' with %d-fold StratifiedGroupKFold...", name, effective_folds)
        res = _evaluate_model_group_cv(estimator, X, y, groups, classes, cv)
        oof_cache[name] = (res.pop("_track_labels"), res.pop("_track_preds"))
        benchmark[name] = res
        logger.info(
            "  %s -> track_acc=%.4f | macro_f1=%.4f | top3=%.4f | log_loss=%.4f | seg_acc=%.4f",
            name,
            res["oof_track_accuracy"],
            res["oof_track_macro_f1"],
            res["oof_track_top3_accuracy"],
            res["oof_track_log_loss"],
            res["oof_segment_accuracy"],
        )

    best_name = max(
        benchmark.keys(),
        key=lambda n: (benchmark[n]["oof_track_macro_f1"], benchmark[n]["oof_track_accuracy"]),
    )
    best_metrics = benchmark[best_name]
    track_labels, track_preds = oof_cache[best_name]
    report_dict = classification_report(
        track_labels, track_preds, labels=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(track_labels, track_preds, labels=classes)

    logger.info("Refitting winning model '%s' on all %d clean segments...", best_name, len(df))
    best_estimator = candidates[best_name]
    best_estimator.fit(X, y)

    genre_profiles = _compute_genre_profiles(df, feature_cols)
    trained_at = datetime.now(timezone.utc).isoformat()
    versions = _collect_versions()

    metrics_payload: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "trained_at": trained_at,
        "feature_set": feature_set_name,
        "n_features": len(feature_cols),
        "cv_strategy": "StratifiedGroupKFold",
        "cv_folds": effective_folds,
        "random_state": random_state,
        "segment_duration_sec": segment_duration,
        "segment_hop_sec": segment_hop,
        "best_model": best_name,
        "oof_accuracy": best_metrics["oof_track_accuracy"],
        "oof_macro_f1": best_metrics["oof_track_macro_f1"],
        "oof_top2_accuracy": best_metrics["oof_track_top2_accuracy"],
        "oof_top3_accuracy": best_metrics["oof_track_top3_accuracy"],
        "oof_log_loss": best_metrics["oof_track_log_loss"],
        "oof_segment_accuracy": best_metrics["oof_segment_accuracy"],
        "v1_baseline": V1_BASELINE_METRICS if feature_set_name == FEATURE_SET_NAME else None,
        "benchmark": benchmark,
        "classification_report": report_dict,
        "classes": classes,
        "dataset_audit": audit.to_dict(),
        "versions": versions,
    }

    bundle: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_name": best_name,
        "pipeline": best_estimator,
        "feature_names": feature_cols,
        "classes": list(best_estimator.classes_),
        "audio_config": {
            "feature_set": feature_set_name,
            "sample_rate": SAMPLE_RATE,
            "duration_sec": DURATION_SEC,
            "segment_duration_sec": segment_duration,
            "segment_hop_sec": segment_hop,
            "n_mfcc": N_MFCC,
        },
        "genre_profiles": genre_profiles,
        "metrics": {
            "oof_accuracy": best_metrics["oof_track_accuracy"],
            "oof_macro_f1": best_metrics["oof_track_macro_f1"],
            "oof_top2_accuracy": best_metrics["oof_track_top2_accuracy"],
            "oof_top3_accuracy": best_metrics["oof_track_top3_accuracy"],
            "oof_log_loss": best_metrics["oof_track_log_loss"],
            "cv_folds": effective_folds,
            "cv_accuracy_mean": best_metrics["cv_track_accuracy_mean"],
            "cv_accuracy_std": best_metrics["cv_track_accuracy_std"],
            "cv_f1_macro_mean": best_metrics["cv_track_f1_macro_mean"],
            "cv_f1_macro_std": best_metrics["cv_track_f1_macro_std"],
        },
        "versions": versions,
        "trained_at": trained_at,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out)
    logger.info("Saved v2 model bundle to %s", model_out)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    plot_confusion_matrix(
        cm,
        classes,
        reports_dir / "confusion_matrix.png",
        title=(
            f"GenreGennie v2 Confusion Matrix — {best_name}\n"
            f"Track OOF Acc: {best_metrics['oof_track_accuracy']:.1%} | "
            f"Macro-F1: {best_metrics['oof_track_macro_f1']:.3f} | "
            f"Top-3: {best_metrics['oof_track_top3_accuracy']:.1%}"
        ),
    )
    plot_model_comparison(
        benchmark,
        best_name,
        reports_dir / "model_comparison.png",
        v1_macro_f1=V1_BASELINE_METRICS["macro_f1"]
        if feature_set_name == FEATURE_SET_NAME
        else None,
    )
    plot_per_class_f1(report_dict, classes, reports_dir / "per_class_f1.png")
    logger.info("Saved dark-studio evaluation reports to %s", reports_dir)

    return metrics_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark GenreGennie v2 multi-segment genre classifiers."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    source.add_argument("--features-csv", type=Path, default=None)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_FEATURES_CACHE)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--feature-set-name", type=str, default=None)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--segment-duration", type=float, default=SEGMENT_DURATION_SEC)
    parser.add_argument("--segment-hop", type=float, default=SEGMENT_HOP_SEC)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--no-ensemble", action="store_true")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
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
        df, feature_cols, audit = build_segment_dataset_from_audio_dir(
            data_dir=args.data_dir,
            cache_path=args.cache_path,
            force_recompute=args.force_recompute,
            segment_duration=args.segment_duration,
            segment_hop=args.segment_hop,
            n_jobs=args.n_jobs,
        )
        feature_set_name = FEATURE_SET_NAME

    logger.info(
        "Dataset audit: tracks_seen=%d | segments_seen=%d | failed=%d | "
        "exact_dup_tracks=%d | conflict_tracks=%d | final_tracks=%d | final_segments=%d",
        audit.total_tracks_seen,
        audit.total_segments_seen,
        len(audit.failed_files),
        audit.exact_duplicate_tracks_removed,
        audit.conflicting_label_tracks_removed,
        audit.final_tracks,
        audit.final_segments,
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
        include_ensemble=not args.no_ensemble,
        segment_duration=args.segment_duration,
        segment_hop=args.segment_hop,
    )
    print(
        f"Best model: {metrics['best_model']} | "
        f"Track OOF Acc: {metrics['oof_accuracy']:.2%} | "
        f"Macro-F1: {metrics['oof_macro_f1']:.4f} | "
        f"Top-3 Acc: {metrics['oof_top3_accuracy']:.2%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

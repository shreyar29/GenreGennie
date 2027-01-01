"""Cached v2 bundle loader, multi-segment soft-voting inference API, and CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from genregennie.config import (
    DEFAULT_MODEL_PATH,
    DURATION_SEC,
    FEATURE_SET_NAME,
    MODEL_SCHEMA_VERSION,
    SAMPLE_RATE,
    SEGMENT_DURATION_SEC,
    SEGMENT_HOP_SEC,
)
from genregennie.features import (
    AudioValidationError,
    extract_segments_from_signal,
    load_audio,
    segments_to_matrix,
    summarize_audio_traits,
)

logger = logging.getLogger(__name__)

REQUIRED_BUNDLE_KEYS = frozenset(
    {"schema_version", "pipeline", "feature_names", "classes", "audio_config"}
)


@dataclass
class SegmentPrediction:
    """Prediction details for a single analyzed time window."""

    segment_idx: int
    start_sec: float
    end_sec: float
    genre: str
    confidence: float
    probabilities: dict[str, float]


@dataclass
class PredictionResult:
    """Aggregated track-level prediction plus segment timeline and acoustic summary."""

    file: str
    genre: str
    confidence: float
    top_k: list[tuple[str, float]]
    probabilities: dict[str, float]
    duration_analyzed_sec: float
    model_name: str
    segment_count: int = 1
    segment_consensus: str = "1/1"
    entropy_normalized: float = 0.0
    segments: list[SegmentPrediction] = field(default_factory=list)
    audio_summary: dict[str, float] = field(default_factory=dict)

    def to_dict(self, include_segments: bool = True) -> dict[str, Any]:
        payload = asdict(self)
        if not include_segments:
            payload.pop("segments", None)
        return payload


def _validate_bundle(bundle: Any, model_path: Path) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        raise ValueError(
            f"Unsupported legacy model format in {model_path}. "
            "Retrain with `python -m genregennie.train` to generate a v2 bundle."
        )
    missing = REQUIRED_BUNDLE_KEYS - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle {model_path} is missing keys: {sorted(missing)}")
    if bundle["schema_version"] != MODEL_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible model schema version {bundle['schema_version']} "
            f"(expected {MODEL_SCHEMA_VERSION}). Retrain with `python -m genregennie.train`."
        )
    return bundle


@lru_cache(maxsize=4)
def _load_bundle_cached(resolved_path: str) -> dict[str, Any]:
    path = Path(resolved_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train a model first with `python -m genregennie.train`."
        )
    return _validate_bundle(joblib.load(path), path)


def load_model_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Lazily load and cache a validated GenreGennie v2 model bundle."""
    return _load_bundle_cached(str(Path(model_path).expanduser().resolve()))


def clear_model_cache() -> None:
    """Clear the in-process model bundle cache."""
    _load_bundle_cached.cache_clear()


def predict_from_signal(
    y: np.ndarray,
    sr: int,
    file_label: str = "<audio>",
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
) -> PredictionResult:
    """Predict genre by soft-voting segment probabilities across an in-memory waveform."""
    bundle = load_model_bundle(model_path)
    audio_cfg = bundle["audio_config"]
    if audio_cfg.get("feature_set") != FEATURE_SET_NAME:
        raise ValueError(
            f"Model expects feature_set='{audio_cfg.get('feature_set')}', "
            f"but live extractor produces '{FEATURE_SET_NAME}'."
        )

    seg_dur = float(audio_cfg.get("segment_duration_sec", SEGMENT_DURATION_SEC))
    seg_hop = float(audio_cfg.get("segment_hop_sec", SEGMENT_HOP_SEC))
    n_mfcc = int(audio_cfg.get("n_mfcc", 20))

    segment_dicts = extract_segments_from_signal(
        y,
        sr=sr,
        n_mfcc=n_mfcc,
        segment_duration=seg_dur,
        segment_hop=seg_hop,
    )
    feature_names: list[str] = list(bundle["feature_names"])
    X_seg = segments_to_matrix(segment_dicts, feature_names)

    pipeline = bundle["pipeline"]
    classes: list[str] = [str(c) for c in bundle["classes"]]
    seg_probs_mat = pipeline.predict_proba(X_seg)

    mean_probs = np.mean(seg_probs_mat, axis=0)
    probabilities = {cls: float(prob) for cls, prob in zip(classes, mean_probs, strict=True)}
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    best_genre, best_conf = ranked[0]

    # Normalized Shannon entropy in [0, 1] — 0 = completely certain, 1 = uniform uncertainty.
    clipped = np.clip(mean_probs, 1e-12, 1.0)
    entropy_norm = float(-np.sum(clipped * np.log(clipped)) / np.log(len(classes)))

    seg_preds: list[SegmentPrediction] = []
    agree_count = 0
    for seg_dict, row_probs in zip(segment_dicts, seg_probs_mat, strict=True):
        seg_prob_map = {cls: float(p) for cls, p in zip(classes, row_probs, strict=True)}
        top_idx = int(np.argmax(row_probs))
        seg_genre = classes[top_idx]
        if seg_genre == best_genre:
            agree_count += 1
        seg_preds.append(
            SegmentPrediction(
                segment_idx=int(seg_dict["segment_idx"]),
                start_sec=float(seg_dict["start_sec"]),
                end_sec=float(seg_dict["end_sec"]),
                genre=seg_genre,
                confidence=float(row_probs[top_idx]),
                probabilities=seg_prob_map,
            )
        )

    return PredictionResult(
        file=file_label,
        genre=best_genre,
        confidence=best_conf,
        top_k=ranked[: max(1, top_k)],
        probabilities=probabilities,
        duration_analyzed_sec=round(float(y.size) / float(sr), 2),
        model_name=str(bundle.get("model_name", "unknown")),
        segment_count=len(seg_preds),
        segment_consensus=f"{agree_count}/{len(seg_preds)}",
        entropy_normalized=round(entropy_norm, 4),
        segments=seg_preds,
        audio_summary=summarize_audio_traits(segment_dicts),
    )


def predict_genre(
    file_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
    max_duration: float | None = None,
) -> PredictionResult:
    """Load an audio file and predict its genre via multi-segment soft voting."""
    bundle = load_model_bundle(model_path)
    audio_cfg = bundle["audio_config"]
    sr = int(audio_cfg.get("sample_rate", SAMPLE_RATE))
    duration = (
        float(max_duration)
        if max_duration is not None
        else float(audio_cfg.get("duration_sec", DURATION_SEC))
    )

    path = Path(file_path)
    y, loaded_sr = load_audio(path, sr=sr, duration=duration)
    return predict_from_signal(
        y,
        sr=loaded_sr,
        file_label=path.name,
        model_path=model_path,
        top_k=top_k,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict musical genre using GenreGennie v2 multi-segment soft voting."
    )
    parser.add_argument("audio_files", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-duration", type=float, default=DURATION_SEC)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-segments", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    results: list[dict[str, Any]] = []
    exit_code = 0

    for audio_path in args.audio_files:
        try:
            pred = predict_genre(
                audio_path,
                model_path=args.model,
                top_k=args.top_k,
                max_duration=args.max_duration,
            )
        except (AudioValidationError, FileNotFoundError, ValueError, ImportError) as exc:
            print(f"Error processing '{audio_path}': {exc}", file=sys.stderr)
            exit_code = 1
            continue

        if args.json:
            results.append(pred.to_dict(include_segments=not args.no_segments))
        else:
            top_str = ", ".join(f"{genre} ({prob:.1%})" for genre, prob in pred.top_k)
            bpm = pred.audio_summary.get("tempo_bpm", 0.0)
            print(
                f"{audio_path.name} -> {pred.genre.upper()} ({pred.confidence:.1%}) | "
                f"consensus {pred.segment_consensus} | ~{bpm:.0f} BPM | "
                f"analyzed {pred.duration_analyzed_sec:.1f}s | top-{len(pred.top_k)}: {top_str}"
            )

    if args.json:
        print(json.dumps(results, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

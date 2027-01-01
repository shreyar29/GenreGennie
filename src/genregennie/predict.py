"""Model loading, single/batch audio genre prediction, and CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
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
)
from genregennie.features import (
    AudioValidationError,
    extract_features_from_signal,
    features_to_vector,
    load_audio,
)

logger = logging.getLogger(__name__)

REQUIRED_BUNDLE_KEYS = frozenset(
    {"schema_version", "pipeline", "feature_names", "classes", "audio_config"}
)


@dataclass
class PredictionResult:
    """Structured prediction output for a single audio file."""

    file: str
    genre: str
    confidence: float
    top_k: list[tuple[str, float]]
    probabilities: dict[str, float]
    duration_analyzed_sec: float
    model_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_bundle(bundle: Any, model_path: Path) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        raise ValueError(
            f"Unsupported legacy model format in {model_path}. "
            "Retrain with `python -m genregennie.train` to generate a versioned bundle."
        )
    missing = REQUIRED_BUNDLE_KEYS - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle {model_path} is missing keys: {sorted(missing)}")
    if bundle["schema_version"] != MODEL_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible model schema version {bundle['schema_version']} "
            f"(expected {MODEL_SCHEMA_VERSION})."
        )
    return bundle


@lru_cache(maxsize=4)
def _load_bundle_cached(resolved_path: str) -> dict[str, Any]:
    path = Path(resolved_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train a model first with `python -m genregennie.train`."
        )
    bundle = joblib.load(path)
    return _validate_bundle(bundle, path)


def load_model_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Lazily load and cache a validated GenreGennie model bundle."""
    return _load_bundle_cached(str(Path(model_path).expanduser().resolve()))


def clear_model_cache() -> None:
    """Clear the in-process model bundle cache (useful in tests or after retraining)."""
    _load_bundle_cached.cache_clear()


def predict_from_signal(
    y: np.ndarray,
    sr: int,
    file_label: str = "<audio>",
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
) -> PredictionResult:
    """Predict genre probabilities from an in-memory mono audio waveform."""
    bundle = load_model_bundle(model_path)
    audio_cfg = bundle["audio_config"]
    if audio_cfg.get("feature_set") != FEATURE_SET_NAME:
        raise ValueError(
            f"Model expects feature_set='{audio_cfg.get('feature_set')}', "
            f"but live extractor produces '{FEATURE_SET_NAME}'. "
            "Retrain from raw audio (`--data-dir`) for live audio inference."
        )

    features = extract_features_from_signal(
        y,
        sr=sr,
        n_mfcc=int(audio_cfg.get("n_mfcc", 20)),
    )
    feature_names: list[str] = list(bundle["feature_names"])
    vector = features_to_vector(features, feature_names)

    pipeline = bundle["pipeline"]
    classes: list[str] = [str(c) for c in bundle["classes"]]
    probs_raw = pipeline.predict_proba(vector)[0]
    probabilities = {cls: float(prob) for cls, prob in zip(classes, probs_raw, strict=True)}
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    best_genre, best_conf = ranked[0]

    return PredictionResult(
        file=file_label,
        genre=best_genre,
        confidence=best_conf,
        top_k=ranked[: max(1, top_k)],
        probabilities=probabilities,
        duration_analyzed_sec=round(float(y.size) / float(sr), 2),
        model_name=str(bundle.get("model_name", "unknown")),
    )


def predict_genre(
    file_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
) -> PredictionResult:
    """Load an audio file and predict its genre with class probabilities."""
    bundle = load_model_bundle(model_path)
    audio_cfg = bundle["audio_config"]
    sr = int(audio_cfg.get("sample_rate", SAMPLE_RATE))
    duration = float(audio_cfg.get("duration_sec", DURATION_SEC))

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
        description="Predict the musical genre of one or more audio files."
    )
    parser.add_argument(
        "audio_files",
        nargs="+",
        type=Path,
        help="Path(s) to audio files (.wav, .mp3, .flac, .ogg).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained GenreGennie model bundle (default: %(default)s).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top genre predictions to display (default: %(default)s).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit predictions as structured JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    results: list[dict[str, Any]] = []
    exit_code = 0

    for audio_path in args.audio_files:
        try:
            pred = predict_genre(audio_path, model_path=args.model, top_k=args.top_k)
        except (AudioValidationError, FileNotFoundError, ValueError, ImportError) as exc:
            print(f"Error processing '{audio_path}': {exc}", file=sys.stderr)
            exit_code = 1
            continue

        if args.json:
            results.append(pred.to_dict())
        else:
            top_str = ", ".join(f"{genre} ({prob:.1%})" for genre, prob in pred.top_k)
            print(
                f"{audio_path.name} -> {pred.genre.upper()} "
                f"({pred.confidence:.1%}) | analyzed {pred.duration_analyzed_sec:.1f}s | "
                f"top-{len(pred.top_k)}: {top_str}"
            )

    if args.json:
        print(json.dumps(results, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

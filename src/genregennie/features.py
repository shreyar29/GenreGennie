"""Shared audio loading, validation, hashing, and feature extraction utilities."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from genregennie.config import (
    DURATION_SEC,
    MIN_AUDIO_DURATION_SEC,
    N_MFCC,
    N_SPECTRAL_CONTRAST_BANDS,
    SAMPLE_RATE,
    get_feature_names,
)

logger = logging.getLogger(__name__)


class AudioValidationError(ValueError):
    """Raised when an audio file or waveform cannot be safely processed."""


def _require_librosa() -> Any:
    try:
        import librosa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "librosa is required for audio loading and feature extraction. "
            "Install runtime dependencies with: pip install -r requirements.txt"
        ) from exc
    return librosa


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file for duplicate detection."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_audio(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Load mono audio resampled to ``sr`` and capped at ``duration`` seconds.

    Raises ``AudioValidationError`` for missing, empty, corrupt, or too-short files.
    """
    path = Path(file_path)
    if not path.is_file():
        raise AudioValidationError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise AudioValidationError(f"Audio file is empty: {path.name}")

    librosa = _require_librosa()
    try:
        y, loaded_sr = librosa.load(str(path), sr=sr, mono=True, duration=duration)
    except Exception as exc:
        raise AudioValidationError(f"Failed to decode audio file '{path.name}': {exc}") from exc

    validate_signal(y, int(loaded_sr))
    return np.asarray(y, dtype=np.float32), int(loaded_sr)


def validate_signal(y: np.ndarray, sr: int) -> None:
    """Validate that a waveform is finite, long enough, and non-silent."""
    if y is None or y.size == 0:
        raise AudioValidationError("Audio signal is empty.")
    if sr <= 0:
        raise AudioValidationError(f"Invalid sample rate: {sr}")
    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Audio signal contains NaN or infinite values.")

    duration = y.size / float(sr)
    if duration < MIN_AUDIO_DURATION_SEC:
        raise AudioValidationError(
            f"Audio clip too short ({duration:.2f}s). Minimum is {MIN_AUDIO_DURATION_SEC:.2f}s."
        )
    if float(np.max(np.abs(y))) < 1e-6:
        raise AudioValidationError("Audio signal is silent or near-silent.")


def extract_features_from_signal(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> dict[str, float]:
    """Extract the ``genregennie_v1`` feature dictionary from a mono waveform."""
    validate_signal(y, sr)
    librosa = _require_librosa()

    y = np.asarray(y, dtype=np.float32)
    features: dict[str, float] = {}

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    for idx in range(n_mfcc):
        coeff = mfcc[idx]
        features[f"mfcc_{idx + 1}_mean"] = float(np.mean(coeff))
        features[f"mfcc_{idx + 1}_std"] = float(np.std(coeff))

    # Delta MFCCs require an odd window width <= number of frames.
    n_frames = mfcc.shape[1]
    if n_frames >= 3:
        delta_width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
        mfcc_delta = librosa.feature.delta(mfcc, width=delta_width)
    else:
        mfcc_delta = np.zeros_like(mfcc)
    for idx in range(n_mfcc):
        d_coeff = mfcc_delta[idx]
        features[f"mfcc_delta_{idx + 1}_mean"] = float(np.mean(d_coeff))
        features[f"mfcc_delta_{idx + 1}_std"] = float(np.std(d_coeff))

    spectral_specs = {
        "spectral_centroid": librosa.feature.spectral_centroid(y=y, sr=sr),
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr),
        "spectral_rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr),
        "spectral_flatness": librosa.feature.spectral_flatness(y=y),
    }
    for name, values in spectral_specs.items():
        features[f"{name}_mean"] = float(np.mean(values))
        features[f"{name}_std"] = float(np.std(values))

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=N_SPECTRAL_CONTRAST_BANDS - 1)
    for idx in range(contrast.shape[0]):
        features[f"spectral_contrast_{idx + 1}_mean"] = float(np.mean(contrast[idx]))

    zcr = librosa.feature.zero_crossing_rate(y=y)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_stft_mean"] = float(np.mean(chroma))
    features["chroma_stft_std"] = float(np.std(chroma))

    tempo_raw, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_arr = np.atleast_1d(tempo_raw)
    tempo_val = float(tempo_arr[0]) if tempo_arr.size else 0.0
    features["tempo_bpm"] = tempo_val if np.isfinite(tempo_val) else 0.0

    expected = get_feature_names(n_mfcc=n_mfcc)
    if set(features.keys()) != set(expected):
        missing = sorted(set(expected) - set(features.keys()))
        extra = sorted(set(features.keys()) - set(expected))
        raise RuntimeError(f"Feature schema mismatch (missing={missing}, extra={extra})")

    for key, val in features.items():
        if not np.isfinite(val):
            raise AudioValidationError(f"Extracted non-finite feature '{key}' ({val}).")

    return {name: features[name] for name in expected}


def extract_features(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
) -> dict[str, float]:
    """Load an audio file and extract the ``genregennie_v1`` feature dictionary."""
    y, loaded_sr = load_audio(file_path, sr=sr, duration=duration)
    return extract_features_from_signal(y, sr=loaded_sr)


def features_to_vector(
    features: dict[str, float],
    feature_names: list[str] | None = None,
) -> np.ndarray:
    """Convert a feature dict into a 2D float64 array of shape ``(1, n_features)``."""
    names = feature_names if feature_names is not None else get_feature_names()
    missing = [name for name in names if name not in features]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    return np.array([[float(features[name]) for name in names]], dtype=np.float64)

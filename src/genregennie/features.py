"""Shared audio loading, validation, hashing, and single-STFT segment feature extraction."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from genregennie.config import (
    DURATION_SEC,
    HOP_LENGTH,
    MIN_AUDIO_DURATION_SEC,
    N_FFT,
    N_MFCC,
    N_SPECTRAL_CONTRAST_BANDS,
    SAMPLE_RATE,
    SEGMENT_DURATION_SEC,
    SEGMENT_HOP_SEC,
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
    duration: float | None = DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Load mono audio resampled to ``sr`` and optionally capped at ``duration`` seconds."""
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


def _align_frames(arr: np.ndarray, target_frames: int) -> np.ndarray:
    if arr.shape[-1] == target_frames:
        return arr
    if arr.shape[-1] > target_frames:
        return arr[..., :target_frames]
    pad_width = [(0, 0)] * arr.ndim
    pad_width[-1] = (0, target_frames - arr.shape[-1])
    return np.pad(arr, pad_width, mode="edge")


def _compute_frame_matrices(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> dict[str, np.ndarray]:
    """Compute STFT, spectrogram-HPSS, MFCC+deltas, spectral, chroma, and onset matrices once."""
    librosa = _require_librosa()
    y = np.asarray(y, dtype=np.float32)

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_pow = S**2
    n_frames = S.shape[1]

    mel = librosa.feature.melspectrogram(S=S_pow, sr=sr, hop_length=hop_length, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel_db, sr=sr, n_mfcc=n_mfcc)

    if n_frames >= 3:
        delta_width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
        mfcc_delta = librosa.feature.delta(mfcc, width=delta_width)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2, width=delta_width)
    else:
        mfcc_delta = np.zeros_like(mfcc)
        mfcc_delta2 = np.zeros_like(mfcc)

    # Fast spectrogram-domain HPSS (n_fft=1024, kernel_size=17) aligned to n_frames.
    S_hpss = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop_length))
    H_spec, P_spec = librosa.decompose.hpss(S_hpss, kernel_size=17, margin=1.0)
    rms_harm = _align_frames(librosa.feature.rms(S=H_spec, frame_length=1024), n_frames)
    rms_perc = _align_frames(librosa.feature.rms(S=P_spec, frame_length=1024), n_frames)

    onset_env = _align_frames(
        librosa.onset.onset_strength(S=mel_db, sr=sr, hop_length=hop_length)[np.newaxis, :],
        n_frames,
    )

    return {
        "mfcc": mfcc,
        "mfcc_delta": mfcc_delta,
        "mfcc_delta2": mfcc_delta2,
        "spectral_centroid": librosa.feature.spectral_centroid(S=S, sr=sr),
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=sr),
        "spectral_rolloff": librosa.feature.spectral_rolloff(S=S, sr=sr),
        "spectral_flatness": librosa.feature.spectral_flatness(S=S),
        "spectral_contrast": librosa.feature.spectral_contrast(
            S=S, sr=sr, n_bands=N_SPECTRAL_CONTRAST_BANDS - 1
        ),
        "zcr": _align_frames(
            librosa.feature.zero_crossing_rate(y=y, hop_length=hop_length), n_frames
        ),
        "rms": librosa.feature.rms(S=S, frame_length=n_fft),
        "chroma": librosa.feature.chroma_stft(S=S_pow, sr=sr),
        "rms_harm": rms_harm,
        "rms_perc": rms_perc,
        "onset_env": onset_env,
        "n_frames": np.array([n_frames], dtype=np.int64),
    }


def _summarize_slice(
    matrices: dict[str, np.ndarray],
    start_frame: int,
    end_frame: int,
    sr: int,
    hop_length: int,
    n_mfcc: int,
    expected_names: list[str],
) -> dict[str, float]:
    librosa = _require_librosa()
    sl = slice(start_frame, end_frame)
    features: dict[str, float] = {}

    for prefix, mat_key in (
        ("mfcc", "mfcc"),
        ("mfcc_delta", "mfcc_delta"),
        ("mfcc_delta2", "mfcc_delta2"),
    ):
        mat = matrices[mat_key][:, sl]
        for idx in range(n_mfcc):
            coeff = mat[idx]
            features[f"{prefix}_{idx + 1}_mean"] = float(np.mean(coeff))
            features[f"{prefix}_{idx + 1}_std"] = float(np.std(coeff))

    for name in (
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "spectral_flatness",
    ):
        vals = matrices[name][:, sl]
        features[f"{name}_mean"] = float(np.mean(vals))
        features[f"{name}_std"] = float(np.std(vals))

    contrast = matrices["spectral_contrast"][:, sl]
    for idx in range(contrast.shape[0]):
        vals = contrast[idx]
        features[f"spectral_contrast_{idx + 1}_mean"] = float(np.mean(vals))
        features[f"spectral_contrast_{idx + 1}_std"] = float(np.std(vals))

    zcr = matrices["zcr"][:, sl]
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    rms = matrices["rms"][:, sl]
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    chroma = matrices["chroma"][:, sl]
    features["chroma_stft_mean"] = float(np.mean(chroma))
    features["chroma_stft_std"] = float(np.std(chroma))
    chroma_spread = np.std(chroma, axis=0)
    features["chroma_spread_mean"] = float(np.mean(chroma_spread))
    features["chroma_spread_std"] = float(np.std(chroma_spread))

    rms_h = matrices["rms_harm"][:, sl]
    rms_p = matrices["rms_perc"][:, sl]
    features["harmonic_rms_mean"] = float(np.mean(rms_h))
    features["harmonic_rms_std"] = float(np.std(rms_h))
    features["percussive_rms_mean"] = float(np.mean(rms_p))
    features["percussive_rms_std"] = float(np.std(rms_p))
    h_mean = features["harmonic_rms_mean"]
    p_mean = features["percussive_rms_mean"]
    features["percussive_ratio_mean"] = float(p_mean / (h_mean + p_mean + 1e-8))

    onset_seg = matrices["onset_env"][0, sl]
    features["onset_strength_mean"] = float(np.mean(onset_seg))
    features["onset_strength_std"] = float(np.std(onset_seg))

    if onset_seg.size >= 8:
        tempo_raw, _ = librosa.beat.beat_track(
            onset_envelope=onset_seg, sr=sr, hop_length=hop_length
        )
        tempo_arr = np.atleast_1d(tempo_raw)
        tempo_val = float(tempo_arr[0]) if tempo_arr.size else 0.0
    else:
        tempo_val = 0.0
    features["tempo_bpm"] = tempo_val if np.isfinite(tempo_val) else 0.0

    for key in expected_names:
        val = features.get(key)
        if val is None or not np.isfinite(val):
            raise AudioValidationError(f"Extracted invalid feature '{key}' ({val}).")

    return {name: features[name] for name in expected_names}


def extract_segments_from_signal(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    segment_duration: float = SEGMENT_DURATION_SEC,
    segment_hop: float = SEGMENT_HOP_SEC,
) -> list[dict[str, float]]:
    """Extract frame-sliced ``genregennie_v2`` feature dicts for segments of a waveform."""
    validate_signal(y, sr)
    matrices = _compute_frame_matrices(y, sr=sr, n_mfcc=n_mfcc)
    n_frames = int(matrices["n_frames"][0])
    total_duration = y.size / float(sr)
    expected_names = get_feature_names(n_mfcc=n_mfcc)

    win_frames = max(1, int(round(segment_duration * sr / HOP_LENGTH)))
    hop_frames = max(1, int(round(segment_hop * sr / HOP_LENGTH)))

    ranges: list[tuple[int, int]] = []
    if n_frames <= win_frames:
        ranges.append((0, n_frames))
    else:
        for start in range(0, n_frames - win_frames + 1, hop_frames):
            ranges.append((start, start + win_frames))
        # Include trailing remainder if it's at least 60% of a segment window.
        if ranges and (n_frames - ranges[-1][1]) >= int(0.6 * win_frames):
            ranges.append((n_frames - win_frames, n_frames))

    segments: list[dict[str, float]] = []
    for idx, (s_fr, e_fr) in enumerate(ranges):
        feats = _summarize_slice(
            matrices,
            start_frame=s_fr,
            end_frame=e_fr,
            sr=sr,
            hop_length=HOP_LENGTH,
            n_mfcc=n_mfcc,
            expected_names=expected_names,
        )
        start_sec = round(min(s_fr * HOP_LENGTH / float(sr), total_duration), 2)
        end_sec = round(min(e_fr * HOP_LENGTH / float(sr), total_duration), 2)
        row: dict[str, float] = {
            "segment_idx": float(idx),
            "start_sec": start_sec,
            "end_sec": max(end_sec, round(start_sec + 0.1, 2)),
        }
        row.update(feats)
        segments.append(row)

    return segments


def extract_features_from_signal(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> dict[str, float]:
    """Extract a single aggregated ``genregennie_v2`` feature dict for a waveform."""
    validate_signal(y, sr)
    matrices = _compute_frame_matrices(y, sr=sr, n_mfcc=n_mfcc)
    n_frames = int(matrices["n_frames"][0])
    expected_names = get_feature_names(n_mfcc=n_mfcc)
    return _summarize_slice(
        matrices,
        start_frame=0,
        end_frame=n_frames,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_mfcc=n_mfcc,
        expected_names=expected_names,
    )


def extract_features(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
) -> dict[str, float]:
    """Load an audio file and return its aggregated ``genregennie_v2`` feature dictionary."""
    y, loaded_sr = load_audio(file_path, sr=sr, duration=duration)
    return extract_features_from_signal(y, sr=loaded_sr)


def extract_track_segments(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    duration: float | None = DURATION_SEC,
    segment_duration: float = SEGMENT_DURATION_SEC,
    segment_hop: float = SEGMENT_HOP_SEC,
) -> list[dict[str, float]]:
    """Load an audio file and return segment-level ``genregennie_v2`` feature dicts."""
    y, loaded_sr = load_audio(file_path, sr=sr, duration=duration)
    return extract_segments_from_signal(
        y,
        sr=loaded_sr,
        segment_duration=segment_duration,
        segment_hop=segment_hop,
    )


def summarize_audio_traits(segment_dicts: list[dict[str, float]]) -> dict[str, float]:
    """Compute track-level human-readable acoustic summary traits from segment dicts."""
    if not segment_dicts:
        return {}
    keys = (
        "rms_mean",
        "spectral_centroid_mean",
        "percussive_ratio_mean",
        "spectral_contrast_4_mean",
        "zcr_mean",
        "onset_strength_mean",
        "tempo_bpm",
    )
    summary: dict[str, float] = {}
    for key in keys:
        vals = [float(seg[key]) for seg in segment_dicts if key in seg and np.isfinite(seg[key])]
        if vals:
            summary[key] = float(np.median(vals) if key == "tempo_bpm" else np.mean(vals))
    return summary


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


def segments_to_matrix(
    segments: list[dict[str, float]],
    feature_names: list[str] | None = None,
) -> np.ndarray:
    """Convert a list of segment dicts into a 2D float64 matrix ``(n_segments, n_features)``."""
    names = feature_names if feature_names is not None else get_feature_names()
    rows = []
    for seg in segments:
        missing = [name for name in names if name not in seg]
        if missing:
            raise ValueError(f"Segment missing required features: {missing}")
        rows.append([float(seg[name]) for name in names])
    return np.asarray(rows, dtype=np.float64)

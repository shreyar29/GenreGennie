"""Central configuration and feature schema definitions for GenreGennie v2."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data" / "Data" / "genres_original"
DEFAULT_FEATURES_CACHE: Path = PROJECT_ROOT / "data" / "segment_features_v2.csv"
DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "genre_classifier.joblib"
DEFAULT_REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DEFAULT_METRICS_PATH: Path = DEFAULT_REPORTS_DIR / "metrics.json"
DEFAULT_CONFUSION_MATRIX_PATH: Path = DEFAULT_REPORTS_DIR / "confusion_matrix.png"
DEFAULT_MODEL_COMPARISON_PATH: Path = DEFAULT_REPORTS_DIR / "model_comparison.png"
DEFAULT_PER_CLASS_F1_PATH: Path = DEFAULT_REPORTS_DIR / "per_class_f1.png"

SAMPLE_RATE: int = 22050
DURATION_SEC: float = 30.0
MAX_INFERENCE_DURATION_SEC: float = 60.0
MIN_AUDIO_DURATION_SEC: float = 0.5
SEGMENT_DURATION_SEC: float = 3.0
SEGMENT_HOP_SEC: float = 3.0
N_FFT: int = 2048
HOP_LENGTH: int = 512
N_MFCC: int = 20
N_SPECTRAL_CONTRAST_BANDS: int = 7

SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg")
FEATURE_SET_NAME: str = "genregennie_v2"
MODEL_SCHEMA_VERSION: int = 2
RANDOM_STATE: int = 42

# Human-readable acoustic traits used for the UI fingerprint radar chart.
FINGERPRINT_TRAITS: tuple[tuple[str, str], ...] = (
    ("rms_mean", "Energy"),
    ("spectral_centroid_mean", "Brightness"),
    ("percussive_ratio_mean", "Percussiveness"),
    ("spectral_contrast_4_mean", "Harmonic Contrast"),
    ("zcr_mean", "Noisiness (ZCR)"),
    ("tempo_bpm", "Tempo (BPM)"),
)

# Reference benchmark from the previous single-segment v1 pipeline (same deduplicated GTZAN).
V1_BASELINE_METRICS: dict[str, float] = {
    "accuracy": 0.775051,
    "macro_f1": 0.774857,
}


def get_feature_names(
    n_mfcc: int = N_MFCC,
    n_contrast_bands: int = N_SPECTRAL_CONTRAST_BANDS,
) -> list[str]:
    """Return the deterministic ordered feature list for ``genregennie_v2``."""
    names: list[str] = []

    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_{i}_mean")
        names.append(f"mfcc_{i}_std")

    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_delta_{i}_mean")
        names.append(f"mfcc_delta_{i}_std")

    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_delta2_{i}_mean")
        names.append(f"mfcc_delta2_{i}_std")

    for prefix in (
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "spectral_flatness",
    ):
        names.append(f"{prefix}_mean")
        names.append(f"{prefix}_std")

    for i in range(1, n_contrast_bands + 1):
        names.append(f"spectral_contrast_{i}_mean")
        names.append(f"spectral_contrast_{i}_std")

    names.extend(
        [
            "zcr_mean",
            "zcr_std",
            "rms_mean",
            "rms_std",
            "chroma_stft_mean",
            "chroma_stft_std",
            "chroma_spread_mean",
            "chroma_spread_std",
            "harmonic_rms_mean",
            "harmonic_rms_std",
            "percussive_rms_mean",
            "percussive_rms_std",
            "percussive_ratio_mean",
            "onset_strength_mean",
            "onset_strength_std",
            "tempo_bpm",
        ]
    )
    return names

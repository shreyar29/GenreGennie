"""Central configuration and feature schema definitions for GenreGennie."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data" / "Data" / "genres_original"
DEFAULT_FEATURES_CACHE: Path = PROJECT_ROOT / "data" / "extracted_features.csv"
DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "genre_classifier.joblib"
DEFAULT_REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DEFAULT_METRICS_PATH: Path = DEFAULT_REPORTS_DIR / "metrics.json"
DEFAULT_CONFUSION_MATRIX_PATH: Path = DEFAULT_REPORTS_DIR / "confusion_matrix.png"
DEFAULT_MODEL_COMPARISON_PATH: Path = DEFAULT_REPORTS_DIR / "model_comparison.png"

SAMPLE_RATE: int = 22050
DURATION_SEC: float = 30.0
MIN_AUDIO_DURATION_SEC: float = 0.5
N_MFCC: int = 20
N_SPECTRAL_CONTRAST_BANDS: int = 7

SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg")
FEATURE_SET_NAME: str = "genregennie_v1"
MODEL_SCHEMA_VERSION: int = 1
RANDOM_STATE: int = 42


def get_feature_names(
    n_mfcc: int = N_MFCC,
    n_contrast_bands: int = N_SPECTRAL_CONTRAST_BANDS,
) -> list[str]:
    """Return the ordered list of feature column names for ``genregennie_v1``."""
    names: list[str] = []

    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_{i}_mean")
        names.append(f"mfcc_{i}_std")

    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_delta_{i}_mean")
        names.append(f"mfcc_delta_{i}_std")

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

    names.extend(
        [
            "zcr_mean",
            "zcr_std",
            "rms_mean",
            "rms_std",
            "chroma_stft_mean",
            "chroma_stft_std",
            "tempo_bpm",
        ]
    )
    return names

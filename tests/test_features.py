"""Unit tests for v2 audio validation, hashing, and multi-segment feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genregennie.config import N_MFCC, SAMPLE_RATE, get_feature_names
from genregennie.features import (
    AudioValidationError,
    compute_file_sha256,
    extract_features_from_signal,
    extract_segments_from_signal,
    features_to_vector,
    load_audio,
    validate_signal,
)


def test_feature_names_unique_and_expected_count() -> None:
    names = get_feature_names(n_mfcc=N_MFCC)
    assert len(names) == len(set(names))
    # 60*2 MFCC/d/d2 + 8 spectral + 14 contrast + 4 zcr/rms + 4 chroma + 5 hpss + 3 rhythm
    assert len(names) == 158


def test_compute_file_sha256_consistent(tmp_path: Path) -> None:
    file_a = tmp_path / "a.bin"
    file_b = tmp_path / "b.bin"
    file_a.write_bytes(b"genregennie-v2-test")
    file_b.write_bytes(b"genregennie-v2-test")
    assert compute_file_sha256(file_a) == compute_file_sha256(file_b)


def test_validate_signal_rejects_bad_inputs() -> None:
    with pytest.raises(AudioValidationError, match="empty"):
        validate_signal(np.array([], dtype=np.float32), SAMPLE_RATE)

    with pytest.raises(AudioValidationError, match="NaN"):
        bad = np.ones(SAMPLE_RATE, dtype=np.float32)
        bad[10] = np.nan
        validate_signal(bad, SAMPLE_RATE)

    with pytest.raises(AudioValidationError, match="too short"):
        validate_signal(np.ones(100, dtype=np.float32) * 0.5, SAMPLE_RATE)

    with pytest.raises(AudioValidationError, match="silent"):
        validate_signal(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)


def test_load_audio_rejects_missing_and_empty_file(tmp_path: Path) -> None:
    with pytest.raises(AudioValidationError, match="not found"):
        load_audio(tmp_path / "missing.wav")

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioValidationError, match="empty"):
        load_audio(empty)


def test_features_to_vector_order_and_missing_check() -> None:
    names = get_feature_names()
    sample = {name: float(idx) for idx, name in enumerate(names)}
    vec = features_to_vector(sample, names)
    assert vec.shape == (1, len(names))
    assert np.allclose(vec[0], np.arange(len(names), dtype=np.float64))

    del sample[names[0]]
    with pytest.raises(ValueError, match="Missing required features"):
        features_to_vector(sample, names)


def test_extract_segments_and_features_from_synthetic_signal() -> None:
    pytest.importorskip("librosa")
    duration = 6.5
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    segments = extract_segments_from_signal(
        tone, sr=SAMPLE_RATE, segment_duration=3.0, segment_hop=3.0
    )
    assert len(segments) == 2
    expected = set(get_feature_names())
    for seg in segments:
        assert expected.issubset(seg.keys())
        assert seg["end_sec"] > seg["start_sec"]
        assert all(np.isfinite(val) for val in seg.values())

    agg = extract_features_from_signal(tone, sr=SAMPLE_RATE)
    assert list(agg.keys()) == get_feature_names()
    assert all(np.isfinite(val) for val in agg.values())

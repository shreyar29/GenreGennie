"""GenreGennie — Interactive Streamlit web application for music genre classification."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genregennie.config import (  # noqa: E402
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_MODEL_COMPARISON_PATH,
    DEFAULT_MODEL_PATH,
    SUPPORTED_AUDIO_EXTENSIONS,
)
from genregennie.features import AudioValidationError, load_audio  # noqa: E402
from genregennie.predict import load_model_bundle, predict_from_signal  # noqa: E402

st.set_page_config(
    page_title="GenreGennie — Music Genre Classifier",
    page_icon="🎵",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_cached_bundle(model_path: str) -> dict:
    return load_model_bundle(model_path)


def render_probability_chart(probabilities: dict[str, float], predicted_genre: str) -> plt.Figure:
    ranked = sorted(probabilities.items(), key=lambda item: item[1])
    labels = [name.capitalize() for name, _ in ranked]
    values = [prob * 100.0 for _, prob in ranked]
    colors = ["#2563eb" if name == predicted_genre else "#cbd5e1" for name, _ in ranked]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    bars = ax.barh(labels, values, color=colors, edgecolor="none")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Predicted Probability (%)")
    ax.set_title("Genre Probability Distribution")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values, strict=True):
        ax.text(
            min(val + 1.5, 99),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
        )

    fig.tight_layout()
    return fig


def render_waveform_and_spectrogram(y: np.ndarray, sr: int) -> plt.Figure:
    import librosa  # type: ignore[import-untyped]
    import librosa.display  # type: ignore[import-untyped]

    fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=False)
    times = np.linspace(0, len(y) / float(sr), num=len(y))
    ax_wave.plot(times, y, color="#2563eb", linewidth=0.5)
    ax_wave.set_title("Waveform (Analyzed Segment)")
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_xlim(0, max(times[-1], 0.1))
    ax_wave.spines["top"].set_visible(False)
    ax_wave.spines["right"].set_visible(False)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, x_axis="time", y_axis="mel", sr=sr, ax=ax_spec)
    fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")
    ax_spec.set_title("Mel Spectrogram")

    fig.tight_layout()
    return fig


def render_sidebar(bundle: dict | None) -> None:
    with st.sidebar:
        st.header("Model Card")
        if bundle is None:
            st.warning("No trained model loaded.")
            return

        metrics = bundle.get("metrics", {})
        audio_cfg = bundle.get("audio_config", {})
        versions = bundle.get("versions", {})

        st.markdown(f"**Model:** `{bundle.get('model_name', 'unknown')}`")
        st.markdown(f"**Feature Set:** `{audio_cfg.get('feature_set', 'unknown')}`")
        st.markdown(f"**Features:** {len(bundle.get('feature_names', []))}")
        st.markdown(f"**Genres:** {len(bundle.get('classes', []))}")

        if "oof_accuracy" in metrics:
            col1, col2 = st.columns(2)
            col1.metric("OOF Accuracy", f"{metrics['oof_accuracy']:.1%}")
            col2.metric("Macro-F1", f"{metrics['oof_macro_f1']:.3f}")

        st.caption(
            f"Window: first {audio_cfg.get('duration_sec', 30):.0f}s @ "
            f"{audio_cfg.get('sample_rate', 22050):,} Hz"
        )
        if versions:
            st.caption(f"scikit-learn `{versions.get('scikit-learn', '?')}`")


def main() -> None:
    st.title("🎵 GenreGennie")
    st.markdown(
        "Upload an audio track to classify its musical genre using spectral, rhythmic, "
        "and MFCC acoustic features."
    )

    bundle: dict | None = None
    try:
        bundle = get_cached_bundle(str(DEFAULT_MODEL_PATH))
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Model unavailable: {exc}")
        st.info("Train a fresh model locally with:\n```bash\npython -m genregennie.train\n```")

    render_sidebar(bundle)

    allowed_exts = [ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTENSIONS]
    uploaded_file = st.file_uploader(
        "Upload an audio file (first 30 seconds will be analyzed)",
        type=allowed_exts,
    )

    if uploaded_file is not None and bundle is not None:
        audio_bytes = uploaded_file.getvalue()
        suffix = Path(uploaded_file.name).suffix.lower() or ".wav"
        st.audio(audio_bytes)

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(audio_bytes)
                temp_path = Path(tmp_file.name)

            with st.spinner("Analyzing audio features..."):
                audio_cfg = bundle["audio_config"]
                y, sr = load_audio(
                    temp_path,
                    sr=int(audio_cfg.get("sample_rate", 22050)),
                    duration=float(audio_cfg.get("duration_sec", 30.0)),
                )
                result = predict_from_signal(
                    y,
                    sr=sr,
                    file_label=uploaded_file.name,
                    model_path=DEFAULT_MODEL_PATH,
                    top_k=3,
                )

            st.success(
                f"Predicted genre: **{result.genre.upper()}** "
                f"({result.confidence:.1%} confidence — "
                f"analyzed {result.duration_analyzed_sec:.1f}s)"
            )

            top_cols = st.columns(len(result.top_k))
            for col, (genre, prob) in zip(top_cols, result.top_k, strict=True):
                col.metric(genre.capitalize(), f"{prob:.1%}")

            tab_probs, tab_audio = st.tabs(["Class Probabilities", "Waveform & Spectrogram"])
            with tab_probs:
                prob_fig = render_probability_chart(result.probabilities, result.genre)
                st.pyplot(prob_fig)
                plt.close(prob_fig)
            with tab_audio:
                audio_fig = render_waveform_and_spectrogram(y, sr)
                st.pyplot(audio_fig)
                plt.close(audio_fig)

        except AudioValidationError as exc:
            st.error(f"Could not analyze '{uploaded_file.name}': {exc}")
        except (ValueError, ImportError, OSError) as exc:
            st.error(f"Prediction error: {exc}")
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    if DEFAULT_CONFUSION_MATRIX_PATH.is_file() or DEFAULT_MODEL_COMPARISON_PATH.is_file():
        with st.expander("Evaluation Reports"):
            rep_col1, rep_col2 = st.columns(2)
            if DEFAULT_CONFUSION_MATRIX_PATH.is_file():
                rep_col1.image(str(DEFAULT_CONFUSION_MATRIX_PATH), caption="Confusion Matrix (OOF)")
            if DEFAULT_MODEL_COMPARISON_PATH.is_file():
                rep_col2.image(
                    str(DEFAULT_MODEL_COMPARISON_PATH), caption="Model Comparison (CV Macro-F1)"
                )


if __name__ == "__main__":
    main()

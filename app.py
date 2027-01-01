"""GenreGennie v2 — Studio-grade Streamlit web application for music genre intelligence."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genregennie.config import (  # noqa: E402
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_COMPARISON_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PER_CLASS_F1_PATH,
    MAX_INFERENCE_DURATION_SEC,
    SUPPORTED_AUDIO_EXTENSIONS,
)
from genregennie.features import AudioValidationError, load_audio  # noqa: E402
from genregennie.predict import (  # noqa: E402
    PredictionResult,
    load_model_bundle,
    predict_from_signal,
)

# Dark-studio theme constants matching .streamlit/config.toml
BG_MAIN = "#0B0F19"
BG_CARD = "#131A2A"
BORDER_COLOR = "#222E47"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT = "#6366F1"
ACCENT_CYAN = "#22D3EE"

GENRE_COLORS: dict[str, str] = {
    "blues": "#3B82F6",
    "classical": "#A78BFA",
    "country": "#F59E0B",
    "disco": "#EC4899",
    "hiphop": "#F97316",
    "jazz": "#14B8A6",
    "metal": "#EF4444",
    "pop": "#22D3EE",
    "reggae": "#10B981",
    "rock": "#6366F1",
}

st.set_page_config(
    page_title="GenreGennie — Audio Genre Studio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1260px;
    }}
    .gg-hero {{
        background: linear-gradient(135deg, #131A2A 0%, #1B2542 55%, #1E1B4B 100%);
        border: 1px solid {BORDER_COLOR};
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.1rem;
    }}
    .gg-hero h1 {{
        margin: 0;
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {TEXT_PRIMARY};
    }}
    .gg-hero p {{
        margin: 0.35rem 0 0.8rem 0;
        color: {TEXT_MUTED};
        font-size: 0.98rem;
    }}
    .gg-pill {{
        display: inline-block;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.38);
        color: #C7D2FE;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-right: 0.4rem;
        margin-bottom: 0.2rem;
    }}
    .gg-pred-card {{
        background: linear-gradient(135deg, #131A2A 0%, #18233C 100%);
        border: 1px solid {BORDER_COLOR};
        border-left: 5px solid {ACCENT};
        border-radius: 14px;
        padding: 1.15rem 1.45rem;
        margin: 0.75rem 0 0.9rem 0;
    }}
    .gg-pred-label {{
        color: {TEXT_MUTED};
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }}
    .gg-pred-genre {{
        font-size: 2.15rem;
        font-weight: 800;
        color: {TEXT_PRIMARY};
        line-height: 1.15;
        margin: 0.15rem 0 0.35rem 0;
    }}
    .gg-meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        color: {TEXT_MUTED};
        font-size: 0.87rem;
    }}
    .gg-meta-row strong {{
        color: {TEXT_PRIMARY};
    }}
    .gg-note-card {{
        background: {BG_CARD};
        border: 1px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 1rem 1.2rem;
        font-size: 0.9rem;
        color: {TEXT_MUTED};
    }}
    div[data-testid="stMetric"] {{
        background: {BG_CARD};
        border: 1px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 0.72rem 0.9rem;
    }}
    .gg-side-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.55rem;
        margin: 0.65rem 0 0.75rem 0;
    }}
    .gg-side-kpi {{
        background: {BG_CARD};
        border: 1px solid {BORDER_COLOR};
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
    }}
    .gg-side-kpi-label {{
        font-size: 0.68rem;
        color: {TEXT_MUTED};
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .gg-side-kpi-val {{
        font-size: 1.18rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        line-height: 1.25;
        margin-top: 0.1rem;
    }}
    .gg-side-kpi-delta {{
        font-size: 0.68rem;
        color: #10B981;
        font-weight: 600;
        margin-top: 0.1rem;
    }}
    section[data-testid="stSidebar"] {{
        border-right: 1px solid {BORDER_COLOR};
    }}
</style>
"""


def _style_ax(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=TEXT_PRIMARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color(TEXT_PRIMARY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_COLOR)
    ax.spines["bottom"].set_color(BORDER_COLOR)


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 160) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _show_report_image(path: Path, caption: str) -> None:
    if path.is_file():
        st.image(path.read_bytes(), caption=caption, width="stretch")


@st.cache_resource(show_spinner=False)
def get_cached_bundle(model_path: str) -> dict[str, Any]:
    return load_model_bundle(model_path)


@st.cache_data(show_spinner=False)
def load_metrics_json(metrics_path: str) -> dict[str, Any] | None:
    path = Path(metrics_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _certainty_badge(entropy_norm: float) -> tuple[str, str]:
    if entropy_norm <= 0.30:
        return "High Certainty", "#10B981"
    if entropy_norm <= 0.55:
        return "Moderate Certainty", "#F59E0B"
    return "Blended / Mixed Style", "#EC4899"


def render_probability_chart(probabilities: dict[str, float], predicted_genre: str) -> bytes:
    ranked = sorted(probabilities.items(), key=lambda item: item[1])
    labels = [name.capitalize() for name, _ in ranked]
    values = [prob * 100.0 for _, prob in ranked]
    colors = [
        GENRE_COLORS.get(name, ACCENT) if name == predicted_genre else "#334155"
        for name, _ in ranked
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    _style_ax(fig, ax)
    bars = ax.barh(labels, values, color=colors, edgecolor="none", height=0.68)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Soft-Voted Probability (%)")
    ax.set_title("Genre Probability Distribution", fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", color=BORDER_COLOR, alpha=0.8)
    ax.set_axisbelow(True)

    for bar, (genre, _), val in zip(bars, ranked, values, strict=True):
        ax.text(
            min(val + 1.4, 101),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.8,
            fontweight="bold" if genre == predicted_genre else "normal",
            color=TEXT_PRIMARY if genre == predicted_genre else TEXT_MUTED,
        )

    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def render_timeline_chart(result: PredictionResult) -> bytes:
    top_genres = [
        genre
        for genre, _ in sorted(result.probabilities.items(), key=lambda x: x[1], reverse=True)[:5]
    ]
    x_centers = [(seg.start_sec + seg.end_sec) / 2.0 for seg in result.segments]
    y_stacks = [
        [seg.probabilities.get(genre, 0.0) * 100.0 for seg in result.segments]
        for genre in top_genres
    ]
    colors = [GENRE_COLORS.get(g, ACCENT) for g in top_genres]

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    _style_ax(fig, ax)
    if len(x_centers) == 1:
        bottom = 0.0
        for genre, ys, color in zip(top_genres, y_stacks, colors, strict=True):
            ax.bar(x_centers, ys, bottom=bottom, width=1.8, color=color, label=genre.capitalize())
            bottom += ys[0]
    else:
        ax.stackplot(
            x_centers,
            y_stacks,
            labels=[g.capitalize() for g in top_genres],
            colors=colors,
            alpha=0.88,
        )
    ax.set_ylim(0, 100)
    ax.set_xlabel("Track Position (s)")
    ax.set_ylabel("Segment Probability (%)")
    ax.set_title("Segment-by-Segment Genre Evolution (Top 5 Genres)", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", color=BORDER_COLOR, alpha=0.6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=5,
        frameon=False,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.8,
    )
    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def render_acoustic_radar(
    audio_summary: dict[str, float],
    predicted_genre: str,
    genre_profiles: dict[str, Any],
) -> bytes | None:
    traits = genre_profiles.get("traits", [])
    bounds = genre_profiles.get("bounds", {})
    genre_avg = genre_profiles.get("genres", {}).get(predicted_genre, {})
    if not traits or not genre_avg:
        return None

    labels: list[str] = []
    track_vals: list[float] = []
    ref_vals: list[float] = []

    for item in traits:
        key = item["key"]
        if key not in audio_summary or key not in bounds or key not in genre_avg:
            continue
        lo = bounds[key]["min"]
        hi = bounds[key]["max"]
        span = max(hi - lo, 1e-6)
        labels.append(item["label"])
        track_vals.append(float(np.clip((audio_summary[key] - lo) / span, 0.05, 1.0)))
        ref_vals.append(float(np.clip((genre_avg[key] - lo) / span, 0.05, 1.0)))

    if len(labels) < 3:
        return None

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    track_vals += track_vals[:1]
    ref_vals += ref_vals[:1]

    fig, ax = plt.subplots(figsize=(5.1, 4.2), subplot_kw={"polar": True})
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor("#0F1523")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels, color=TEXT_PRIMARY, fontsize=8.8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], color=TEXT_MUTED, fontsize=7)
    ax.grid(color=BORDER_COLOR, alpha=0.85)
    ax.spines["polar"].set_color(BORDER_COLOR)

    genre_color = GENRE_COLORS.get(predicted_genre, ACCENT)
    ax.plot(
        angles,
        ref_vals,
        color=genre_color,
        linewidth=2.0,
        linestyle="--",
        label=f"Avg {predicted_genre.capitalize()}",
    )
    ax.fill(angles, ref_vals, color=genre_color, alpha=0.14)
    ax.plot(angles, track_vals, color=ACCENT_CYAN, linewidth=2.3, label="This Track")
    ax.fill(angles, track_vals, color=ACCENT_CYAN, alpha=0.22)
    ax.set_title(
        "Acoustic Fingerprint vs. Genre Average",
        color=TEXT_PRIMARY,
        fontweight="bold",
        pad=16,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
        frameon=False,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.8,
    )
    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def render_audio_visuals(y: np.ndarray, sr: int) -> bytes:
    import librosa  # type: ignore[import-untyped]
    import librosa.display  # type: ignore[import-untyped]

    fig, (ax_wave, ax_spec, ax_hpss) = plt.subplots(3, 1, figsize=(8.8, 6.8))
    times = np.linspace(0, len(y) / float(sr), num=len(y))

    _style_ax(fig, ax_wave)
    ax_wave.plot(times, y, color=ACCENT_CYAN, linewidth=0.55, alpha=0.92)
    ax_wave.set_title("Waveform (Analyzed Segment)", fontweight="bold")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_xlim(0, max(times[-1], 0.1))
    ax_wave.grid(axis="x", linestyle="--", color=BORDER_COLOR, alpha=0.5)

    _style_ax(fig, ax_spec)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(
        mel_db, x_axis="time", y_axis="mel", sr=sr, ax=ax_spec, cmap="magma"
    )
    cbar = fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_MUTED, fontsize=8)
    ax_spec.set_title("Mel Spectrogram", fontweight="bold")
    ax_spec.set_ylabel("Hz")

    _style_ax(fig, ax_hpss)
    S_hpss = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    H_spec, P_spec = librosa.decompose.hpss(S_hpss, kernel_size=17, margin=1.0)
    rms_h = librosa.feature.rms(S=H_spec, frame_length=1024)[0]
    rms_p = librosa.feature.rms(S=P_spec, frame_length=1024)[0]
    t_frames = librosa.frames_to_time(np.arange(len(rms_h)), sr=sr, hop_length=512)
    ax_hpss.plot(t_frames, rms_h, color="#A78BFA", linewidth=1.5, label="Harmonic Energy")
    ax_hpss.plot(
        t_frames, rms_p, color="#F59E0B", linewidth=1.5, alpha=0.9, label="Percussive Energy"
    )
    ax_hpss.set_title("Harmonic vs. Percussive Energy Envelope (HPSS)", fontweight="bold")
    ax_hpss.set_xlabel("Time (s)")
    ax_hpss.set_ylabel("RMS")
    ax_hpss.set_xlim(0, max(t_frames[-1], 0.1))
    ax_hpss.grid(axis="both", linestyle="--", color=BORDER_COLOR, alpha=0.5)
    ax_hpss.legend(loc="upper right", frameon=False, labelcolor=TEXT_PRIMARY, fontsize=8.5)

    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def render_summary_card_png(result: PredictionResult) -> bytes:
    """Create a polished shareable dark-studio PNG summary card for everyday users."""
    genre_color = GENRE_COLORS.get(result.genre, ACCENT)
    cert_label, cert_color = _certainty_badge(result.entropy_normalized)
    bpm = result.audio_summary.get("tempo_bpm", 0.0)
    perc_pct = result.audio_summary.get("percussive_ratio_mean", 0.0) * 100.0
    brightness = result.audio_summary.get("spectral_centroid_mean", 0.0)

    fig = plt.figure(figsize=(8.0, 4.4), facecolor=BG_MAIN)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_MAIN)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 55)
    ax.axis("off")

    # Outer card & colored left accent stripe
    card = mpatches.FancyBboxPatch(
        (2.5, 2.5),
        95,
        50,
        boxstyle="round,pad=0.6,rounding_size=2.2",
        linewidth=1.2,
        edgecolor=BORDER_COLOR,
        facecolor=BG_CARD,
    )
    ax.add_patch(card)
    stripe = mpatches.FancyBboxPatch(
        (2.5, 2.5),
        1.4,
        50,
        boxstyle="round,pad=0.0,rounding_size=0.7",
        linewidth=0,
        facecolor=genre_color,
    )
    ax.add_patch(stripe)

    # Header
    ax.text(
        7.0,
        47.5,
        "GENREGENNIE  ·  AUDIO GENRE REPORT",
        color=TEXT_MUTED,
        fontsize=9,
        fontweight="bold",
    )
    ax.text(94.0, 47.5, cert_label, color=cert_color, fontsize=8.8, fontweight="bold", ha="right")
    ax.text(7.0, 42.8, f"Track: {result.file[:52]}", color="#CBD5E1", fontsize=10)

    # Hero predicted genre
    ax.text(7.0, 32.0, result.genre.upper(), color=TEXT_PRIMARY, fontsize=34, fontweight="bold")
    ax.text(
        7.0,
        25.5,
        f"{result.confidence:.1%} confidence",
        color=genre_color,
        fontsize=15,
        fontweight="bold",
    )

    # Left-side quick facts
    facts = [
        ("CONSENSUS", f"{result.segment_consensus} segments"),
        ("TEMPO", f"~{bpm:.0f} BPM"),
        ("PERCUSSIVE", f"{perc_pct:.0f}%"),
        ("BRIGHTNESS", f"{brightness:,.0f} Hz"),
    ]
    for i, (lbl, val) in enumerate(facts):
        col = i % 2
        row = i // 2
        x = 7.0 + col * 22.0
        y = 19.8 - row * 7.8
        ax.text(x, y, lbl, color=TEXT_MUTED, fontsize=7.5, fontweight="bold")
        ax.text(x, y - 3.0, val, color=TEXT_PRIMARY, fontsize=11, fontweight="bold")

    # Right-side top-5 probability bars
    ax.text(55.5, 37.5, "TOP 5 PREDICTIONS", color=TEXT_MUTED, fontsize=8, fontweight="bold")
    top5 = sorted(result.probabilities.items(), key=lambda item: item[1], reverse=True)[:5]
    for idx, (g_name, prob) in enumerate(top5):
        y = 32.0 - idx * 5.6
        bar_bg = mpatches.Rectangle(
            (55.5, y - 1.2), 34.0, 2.6, facecolor="#1F2937", edgecolor="none"
        )
        ax.add_patch(bar_bg)
        bar_fg = mpatches.Rectangle(
            (55.5, y - 1.2),
            max(0.4, 34.0 * prob),
            2.6,
            facecolor=GENRE_COLORS.get(g_name, ACCENT) if idx == 0 else "#475569",
            edgecolor="none",
        )
        ax.add_patch(bar_fg)
        ax.text(
            55.5,
            y + 2.0,
            g_name.capitalize(),
            color=TEXT_PRIMARY,
            fontsize=8.8,
            fontweight="bold" if idx == 0 else "normal",
        )
        ax.text(
            90.5,
            y + 0.1,
            f"{prob:.1%}",
            color=TEXT_PRIMARY if idx == 0 else TEXT_MUTED,
            fontsize=8.8,
            va="center",
            fontweight="bold" if idx == 0 else "normal",
        )

    # Footer
    ax.text(
        7.0,
        4.6,
        f"Model: {result.model_name}  ·  Window: {result.duration_analyzed_sec:.1f}s (3s segments)",
        color=TEXT_MUTED,
        fontsize=7.6,
    )
    ax.text(94.0, 4.6, "genregennie", color=ACCENT, fontsize=8.2, fontweight="bold", ha="right")

    return _fig_to_png_bytes(fig, dpi=180)


def _segments_to_dataframe(result: PredictionResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Segment": s.segment_idx + 1,
                "Start (s)": s.start_sec,
                "End (s)": s.end_sec,
                "Window (s)": f"{s.start_sec:.1f} – {s.end_sec:.1f}",
                "Top Genre": s.genre.capitalize(),
                "Confidence": round(s.confidence * 100.0, 1),
            }
            for s in result.segments
        ]
    )


def _append_history(result: PredictionResult, source: str) -> None:
    history: list[dict[str, Any]] = st.session_state.setdefault("history", [])
    history.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "file": result.file,
            "source": source,
            "genre": result.genre.capitalize(),
            "confidence": round(result.confidence * 100.0, 1),
            "consensus": result.segment_consensus,
            "bpm": round(result.audio_summary.get("tempo_bpm", 0.0), 1),
            "duration_s": result.duration_analyzed_sec,
        },
    )
    if len(history) > 50:
        del history[50:]


def _analyze_bytes(
    audio_bytes: bytes,
    filename: str,
    bundle: dict[str, Any],
    max_duration: float,
    top_k: int,
) -> tuple[PredictionResult, np.ndarray, int]:
    suffix = Path(filename).suffix.lower() or ".wav"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            temp_path = Path(tmp_file.name)

        sr_target = int(bundle["audio_config"].get("sample_rate", 22050))
        y, sr = load_audio(temp_path, sr=sr_target, duration=max_duration)
        result = predict_from_signal(
            y,
            sr=sr,
            file_label=filename,
            model_path=DEFAULT_MODEL_PATH,
            top_k=top_k,
        )
        return result, y, sr
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def render_sidebar(
    bundle: dict[str, Any] | None,
    metrics_json: dict[str, Any] | None,
) -> tuple[float, int]:
    with st.sidebar:
        st.markdown("## 🎧 GenreGennie")
        st.caption("Audio Genre Intelligence Studio · v2")
        st.divider()

        st.markdown("### Model Card")
        if bundle is None:
            st.warning("No trained model loaded.")
        else:
            m = bundle.get("metrics", {})
            cfg = bundle.get("audio_config", {})
            v1 = (metrics_json or {}).get("v1_baseline")

            st.markdown(f"**Model:** `{bundle.get('model_name', 'unknown')}`")
            st.markdown(
                f"**Features:** `{len(bundle.get('feature_names', []))}` "
                f"({cfg.get('feature_set', '?')})"
            )
            st.markdown(
                f"**Genres:** `{len(bundle.get('classes', []))}` · "
                f"`{cfg.get('segment_duration_sec', 3):.0f}s` windows"
            )

            if "oof_accuracy" in m:
                delta_html = (
                    f'<div class="gg-side-kpi-delta">'
                    f"↑ {(m['oof_accuracy'] - v1['accuracy']) * 100:+.1f} pts vs v1</div>"
                    if v1
                    else ""
                )
                top3_str = f"{m['oof_top3_accuracy']:.1%}" if "oof_top3_accuracy" in m else "—"
                loss_str = f"{m['oof_log_loss']:.3f}" if "oof_log_loss" in m else "—"
                st.markdown(
                    f"""
                    <div class="gg-side-grid">
                        <div class="gg-side-kpi">
                            <div class="gg-side-kpi-label">OOF Accuracy</div>
                            <div class="gg-side-kpi-val">{m["oof_accuracy"]:.1%}</div>
                            {delta_html}
                        </div>
                        <div class="gg-side-kpi">
                            <div class="gg-side-kpi-label">Macro-F1</div>
                            <div class="gg-side-kpi-val">{m["oof_macro_f1"]:.3f}</div>
                        </div>
                        <div class="gg-side-kpi">
                            <div class="gg-side-kpi-label">Top-3 Acc</div>
                            <div class="gg-side-kpi-val">{top3_str}</div>
                        </div>
                        <div class="gg-side-kpi">
                            <div class="gg-side-kpi-label">Log Loss</div>
                            <div class="gg-side-kpi-val">{loss_str}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            versions = bundle.get("versions", {})
            if versions:
                st.caption(
                    f"sklearn `{versions.get('scikit-learn', '?')}` · "
                    f"librosa `{versions.get('librosa', '?')}`"
                )

        st.divider()
        st.markdown("### Analysis Settings")
        max_duration = float(
            st.slider(
                "Max audio window (seconds)",
                min_value=12,
                max_value=int(MAX_INFERENCE_DURATION_SEC),
                value=30,
                step=3,
            )
        )
        top_k = int(st.slider("Top-K predictions shown", min_value=2, max_value=5, value=3))

        st.divider()
        st.caption("Formats: WAV, MP3, FLAC, OGG · Max 200 MB")

    return max_duration, top_k


def render_single_analyzer(
    bundle: dict[str, Any],
    max_duration: float,
    top_k: int,
) -> None:
    uploaded = st.file_uploader(
        "Drop an audio track here to analyze (first 12–60 seconds)",
        type=[ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTENSIONS],
        key="single_uploader",
    )

    if uploaded is None:
        st.markdown(
            f"""
            <div class="gg-note-card">
                <strong style="color:{TEXT_PRIMARY};">Ready to listen.</strong>
                Upload a <code>.wav</code>, <code>.mp3</code>, <code>.flac</code>, or
                <code>.ogg</code> file above to get soft-voted genre predictions, a
                segment-by-segment timeline, an acoustic fingerprint radar chart, and
                harmonic/percussive audio visuals.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    audio_bytes = uploaded.getvalue()
    filename = uploaded.name
    st.audio(audio_bytes)
    cache_key = f"{filename}:{len(audio_bytes)}:{max_duration}:{top_k}"

    try:
        if st.session_state.get("last_key") != cache_key:
            with st.spinner(f"Analyzing {filename} with multi-segment soft voting..."):
                result, y, sr = _analyze_bytes(audio_bytes, filename, bundle, max_duration, top_k)
            st.session_state["last_key"] = cache_key
            st.session_state["last_result"] = result
            st.session_state["last_audio"] = (y, sr)
            st.session_state.pop("last_audio_visuals_png", None)
            _append_history(result, source="Upload")
        else:
            result = st.session_state["last_result"]
            y, sr = st.session_state["last_audio"]
    except AudioValidationError as exc:
        st.error(f"Could not analyze **{filename}**: {exc}")
        return
    except (ValueError, ImportError, OSError) as exc:
        st.error(f"Prediction error: {exc}")
        return

    cert_label, cert_color = _certainty_badge(result.entropy_normalized)
    genre_color = GENRE_COLORS.get(result.genre, ACCENT)
    bpm = result.audio_summary.get("tempo_bpm", 0.0)
    perc_pct = result.audio_summary.get("percussive_ratio_mean", 0.0) * 100.0
    runner_up = result.top_k[1] if len(result.top_k) > 1 else None
    runner_str = f"{runner_up[0].capitalize()} ({runner_up[1]:.1%})" if runner_up else "—"

    st.markdown(
        f"""
        <div class="gg-pred-card" style="border-left-color:{genre_color};">
            <div class="gg-pred-label">Predicted Genre · {filename}</div>
            <div class="gg-pred-genre">
                {result.genre.upper()}
                <span style="font-size:1.15rem; font-weight:600; color:{genre_color};
                             margin-left:0.5rem;">
                    {result.confidence:.1%}
                </span>
                <span style="font-size:0.78rem; font-weight:600; color:{cert_color};
                             background:rgba(255,255,255,0.06); border:1px solid {cert_color};
                             padding:0.18rem 0.6rem; border-radius:999px; margin-left:0.65rem;
                             vertical-align:middle;">
                    {cert_label}
                </span>
            </div>
            <div class="gg-meta-row">
                <span>Segment Consensus: <strong>{result.segment_consensus}</strong></span>
                <span>Runner-up: <strong>{runner_str}</strong></span>
                <span>Est. Tempo: <strong>~{bpm:.0f} BPM</strong></span>
                <span>Percussive Share: <strong>{perc_pct:.0f}%</strong></span>
                <span>Analyzed: <strong>{result.duration_analyzed_sec:.1f}s</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_cols = st.columns(len(result.top_k))
    for col, (genre, prob) in zip(top_cols, result.top_k, strict=True):
        with col:
            st.metric(genre.capitalize(), f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))

    # Active-only selector renders the chosen visual directly in the visible DOM
    # (avoids hidden-tab zero-height image glitches and cuts render cost).
    view = st.segmented_control(
        "Result View",
        options=[
            "📊 Probabilities",
            "⏱️ Genre Timeline",
            "🎛️ Acoustic Fingerprint",
            "🌊 Audio Visuals",
        ],
        default="📊 Probabilities",
        label_visibility="collapsed",
        key="result_view",
    )

    if view == "⏱️ Genre Timeline":
        st.image(render_timeline_chart(result), width="stretch")
        seg_df = _segments_to_dataframe(result)[
            ["Segment", "Window (s)", "Top Genre", "Confidence"]
        ]
        st.dataframe(
            seg_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence (%)", min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )
    elif view == "🎛️ Acoustic Fingerprint":
        genre_profiles = bundle.get("genre_profiles", {})
        radar_png = render_acoustic_radar(result.audio_summary, result.genre, genre_profiles)
        col_r1, col_r2 = st.columns([1.25, 1.0])
        if radar_png is not None:
            col_r1.image(radar_png, width="stretch")
        else:
            col_r1.info("Reference genre profiles unavailable for this model bundle.")
        with col_r2:
            st.markdown("#### Extracted Acoustic Summary")
            st.metric("Estimated Tempo", f"{bpm:.1f} BPM")
            st.metric(
                "Spectral Brightness",
                f"{result.audio_summary.get('spectral_centroid_mean', 0.0):,.0f} Hz",
            )
            st.metric("Percussive Ratio", f"{perc_pct:.1f}%")
            st.metric("RMS Loudness", f"{result.audio_summary.get('rms_mean', 0.0):.4f}")
            st.metric("Zero-Crossing Rate", f"{result.audio_summary.get('zcr_mean', 0.0):.4f}")
    elif view == "🌊 Audio Visuals":
        if "last_audio_visuals_png" not in st.session_state:
            with st.spinner("Rendering waveform, Mel spectrogram & HPSS energy..."):
                st.session_state["last_audio_visuals_png"] = render_audio_visuals(y, sr)
        st.image(st.session_state["last_audio_visuals_png"], width="stretch")
    else:
        st.image(render_probability_chart(result.probabilities, result.genre), width="stretch")

    # Clean Export section serving both everyday listeners and developers
    with st.expander("📤 Export Results (Share Card, CSV & Developer JSON)", expanded=False):
        stem = Path(filename).stem
        seg_csv = _segments_to_dataframe(result).to_csv(index=False)
        card_png = render_summary_card_png(result)
        e1, e2, e3 = st.columns(3)
        e1.download_button(
            label="🖼️ Shareable Card (PNG)",
            data=card_png,
            file_name=f"{stem}_genregennie_card.png",
            mime="image/png",
            width="stretch",
            help="Visual summary card ready for sharing or portfolios.",
        )
        e2.download_button(
            label="📄 Segment Table (CSV)",
            data=seg_csv,
            file_name=f"{stem}_segments.csv",
            mime="text/csv",
            width="stretch",
            help="Spreadsheet-friendly breakdown of each 3-second segment.",
        )
        e3.download_button(
            label="💻 Full Output (JSON)",
            data=json.dumps(result.to_dict(include_segments=True), indent=2),
            file_name=f"{stem}_genregennie.json",
            mime="application/json",
            width="stretch",
            help="Structured JSON with all 10 probabilities, segments & acoustic traits.",
        )


def render_batch_tab(bundle: dict[str, Any], max_duration: float, top_k: int) -> None:
    st.markdown("Upload multiple audio files to classify them in bulk and export the results.")
    files = st.file_uploader(
        "Upload audio files for batch classification",
        type=[ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTENSIONS],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if not files:
        st.info("Select two or more audio tracks above to start batch analysis.")
        return

    if st.button("🚀 Analyze All Files", type="primary"):
        rows: list[dict[str, Any]] = []
        raw_json: list[dict[str, Any]] = []
        progress = st.progress(0, text="Starting batch classification...")

        for idx, f in enumerate(files):
            try:
                res, _, _ = _analyze_bytes(f.getvalue(), f.name, bundle, max_duration, top_k)
                rows.append(
                    {
                        "File": f.name,
                        "Predicted Genre": res.genre.capitalize(),
                        "Confidence": round(res.confidence * 100.0, 1),
                        "Consensus": res.segment_consensus,
                        "Tempo (BPM)": round(res.audio_summary.get("tempo_bpm", 0.0), 1),
                        "Runner-Up": res.top_k[1][0].capitalize() if len(res.top_k) > 1 else "—",
                        "Status": "OK",
                    }
                )
                raw_json.append(res.to_dict(include_segments=False))
                _append_history(res, source="Batch")
            except (AudioValidationError, ValueError, OSError) as exc:
                rows.append(
                    {
                        "File": f.name,
                        "Predicted Genre": "—",
                        "Confidence": 0.0,
                        "Consensus": "—",
                        "Tempo (BPM)": 0.0,
                        "Runner-Up": "—",
                        "Status": f"Error: {exc}",
                    }
                )
            progress.progress(
                (idx + 1) / len(files), text=f"Processed {idx + 1}/{len(files)}: {f.name}"
            )

        progress.empty()
        st.session_state["batch_df"] = pd.DataFrame(rows)
        st.session_state["batch_json"] = raw_json

    if "batch_df" in st.session_state:
        df = st.session_state["batch_df"]
        st.dataframe(
            df,
            hide_index=True,
            width="stretch",
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence (%)", min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )
        ok_df = df[df["Status"] == "OK"]
        if not ok_df.empty:
            counts = ok_df["Predicted Genre"].value_counts()
            fig, ax = plt.subplots(figsize=(7.2, 3.2))
            _style_ax(fig, ax)
            bar_colors = [GENRE_COLORS.get(g.lower(), ACCENT) for g in counts.index]
            ax.bar(counts.index, counts.values, color=bar_colors)
            ax.set_ylabel("Tracks")
            ax.set_title("Batch Predicted Genre Distribution", fontweight="bold")
            fig.tight_layout()
            st.image(_fig_to_png_bytes(fig), width="stretch")

        d1, d2 = st.columns(2)
        d1.download_button(
            "📄 Download Results (CSV)",
            data=df.to_csv(index=False),
            file_name="genregennie_batch_results.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "💻 Download Results (JSON)",
            data=json.dumps(st.session_state.get("batch_json", []), indent=2),
            file_name="genregennie_batch_results.json",
            mime="application/json",
            width="stretch",
        )


def render_evaluation_tab(metrics: dict[str, Any] | None) -> None:
    if metrics is None:
        st.warning(
            "No evaluation report found (`reports/metrics.json`). "
            "Run `python -m genregennie.train` first."
        )
        return

    v1 = metrics.get("v1_baseline")
    k1, k2, k3, k4 = st.columns(4)
    delta_acc = f"{(metrics['oof_accuracy'] - v1['accuracy']) * 100:+.1f} pts vs v1" if v1 else None
    delta_f1 = f"{metrics['oof_macro_f1'] - v1['macro_f1']:+.3f} vs v1" if v1 else None
    k1.metric("Track OOF Accuracy", f"{metrics['oof_accuracy']:.1%}", delta=delta_acc)
    k2.metric("Track Macro-F1", f"{metrics['oof_macro_f1']:.3f}", delta=delta_f1)
    k3.metric("Top-3 Accuracy", f"{metrics.get('oof_top3_accuracy', 0.0):.1%}")
    k4.metric("Log Loss (Lower Better)", f"{metrics.get('oof_log_loss', 0.0):.3f}")

    st.caption(
        f"Validation: `{metrics.get('cv_strategy', 'StratifiedGroupKFold')}` "
        f"({metrics.get('cv_folds', 5)} folds, grouped by `track_id` — zero segment leakage) · "
        f"Winning model: **`{metrics.get('best_model')}`** · "
        f"{metrics.get('n_features')} features · trained `{metrics.get('trained_at', '')[:10]}`"
    )

    c1, c2 = st.columns(2)
    with c1:
        _show_report_image(DEFAULT_MODEL_COMPARISON_PATH, "Model Benchmark (Track-Level Macro-F1)")
    with c2:
        _show_report_image(DEFAULT_PER_CLASS_F1_PATH, "Per-Genre F1 Scores")

    _show_report_image(
        DEFAULT_CONFUSION_MATRIX_PATH, "Row-Normalized Confusion Matrix (Out-of-Fold)"
    )

    report = metrics.get("classification_report", {})
    classes = metrics.get("classes", [])
    if report and classes:
        st.markdown("#### Per-Genre Classification Report")
        rows = [
            {
                "Genre": cls.capitalize(),
                "Precision": round(float(report[cls]["precision"]), 3),
                "Recall": round(float(report[cls]["recall"]), 3),
                "F1-Score": round(float(report[cls]["f1-score"]), 3),
                "Tracks": int(report[cls]["support"]),
            }
            for cls in classes
            if cls in report
        ]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "F1-Score": st.column_config.ProgressColumn(
                    "F1-Score", min_value=0.0, max_value=1.0, format="%.3f"
                )
            },
        )

    audit = metrics.get("dataset_audit", {})
    with st.expander("🔍 Dataset Audit & Leakage Prevention Log"):
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Tracks Scanned", audit.get("total_tracks_seen", 0))
        a2.metric("Clean Segments", audit.get("final_segments", 0))
        a3.metric("Duplicate Tracks Removed", audit.get("exact_duplicate_tracks_removed", 0))
        a4.metric("Conflict Tracks Dropped", audit.get("conflicting_label_tracks_removed", 0))
        if audit.get("failed_files"):
            st.markdown("**Skipped / Corrupt Files:**")
            st.json(audit["failed_files"])
        if audit.get("duplicate_pairs"):
            st.markdown("**Detected Duplicate & Conflicting Pairs:**")
            st.dataframe(
                pd.DataFrame(audit["duplicate_pairs"]),
                hide_index=True,
                width="stretch",
            )

    st.markdown(
        f"""
        <div class="gg-note-card">
            <strong style="color:{TEXT_PRIMARY};">
                Known Limitations &amp; Production Notes:
            </strong><br/>
            • Trained on GTZAN (10 Western genres, ~98 unique tracks/genre); hybrid or
            out-of-distribution genres (e.g., EDM, Lo-Fi, Folk, R&amp;B) map to the closest
            training class.<br/>
            • <code>rock</code> and <code>disco</code> naturally overlap acoustically with
            <code>blues</code>, <code>metal</code>, and <code>pop</code>; inspect Top-3
            probabilities and the segment timeline.<br/>
            • Model bundles use <code>joblib</code> with strict schema &amp; feature-set validation.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history_tab() -> None:
    history = st.session_state.get("history", [])
    if not history:
        st.info(
            "No tracks analyzed yet in this session. Analyze a track or batch to populate history."
        )
        return

    df = pd.DataFrame(history)
    m1, m2, m3 = st.columns(3)
    m1.metric("Tracks Analyzed", len(df))
    m2.metric("Most Common Genre", str(df["genre"].mode().iloc[0]))
    m3.metric("Avg Confidence", f"{df['confidence'].mean():.1f}%")

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "Confidence (%)", min_value=0, max_value=100, format="%.1f%%"
            )
        },
    )
    c1, c2 = st.columns([1, 4])
    c1.download_button(
        "📄 Export History (CSV)",
        data=df.to_csv(index=False),
        file_name="genregennie_session_history.csv",
        mime="text/csv",
    )
    if c2.button("🗑️ Clear History"):
        st.session_state["history"] = []
        st.rerun()


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    bundle: dict[str, Any] | None = None
    metrics_json = load_metrics_json(str(DEFAULT_METRICS_PATH))

    try:
        bundle = get_cached_bundle(str(DEFAULT_MODEL_PATH))
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Model unavailable: {exc}")
        st.info("Train the v2 model locally with: `python -m genregennie.train`")

    max_duration, top_k = render_sidebar(bundle, metrics_json)

    st.markdown(
        """
        <div class="gg-hero">
            <h1>🎧 GenreGennie</h1>
            <p>AI-powered audio genre intelligence with multi-segment soft voting,
               acoustic fingerprinting, and harmonic/percussive analysis.</p>
            <span class="gg-pill">158 Acoustic Features</span>
            <span class="gg-pill">3s Multi-Segment Soft Voting</span>
            <span class="gg-pill">StratifiedGroupKFold CV</span>
            <span class="gg-pill">HPSS Decomposition</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top-level segmented navigation mounts only the active page so charts
    # and evaluation images always render immediately with zero hidden-tab lag.
    page = st.segmented_control(
        "Navigation",
        options=[
            "🎧 Analyze Track",
            "📦 Batch Classifier",
            "📈 Model Evaluation",
            "🕘 Session History",
        ],
        default="🎧 Analyze Track",
        label_visibility="collapsed",
        key="main_nav",
    )

    if page == "📦 Batch Classifier":
        if bundle is not None:
            render_batch_tab(bundle, max_duration, top_k)
    elif page == "📈 Model Evaluation":
        render_evaluation_tab(metrics_json)
    elif page == "🕘 Session History":
        render_history_tab()
    else:
        if bundle is not None:
            render_single_analyzer(bundle, max_duration, top_k)


if __name__ == "__main__":
    main()

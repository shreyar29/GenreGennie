# 🎧 GenreGennie v2 — Audio Genre Intelligence Studio

**Production-ready, end-to-end music genre classification system** powered by single-STFT multi-segment acoustic feature extraction (`librosa`), strictly leakage-free **`StratifiedGroupKFold`** benchmarking (`scikit-learn`), a soft-voting ensemble (`SVC + MLP + ExtraTrees`), a JSON-capable CLI, and a dark-studio **Streamlit** web application.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dark%20Studio%20UI-6366F1?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Track%20OOF%20Acc-86.7%25-10B981)
![Top--3](https://img.shields.io/badge/Top--3%20Acc-97.0%25-22D3EE)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Key Upgrades in v2

- **Multi-Segment Soft Voting (3s windows, single-STFT)** — computes STFT, spectrogram-domain HPSS, MFCC + delta + delta², spectral features, chroma spread, onset strength, and tempo **once per track** and slices frames in NumPy across 3-second segments (**158 key-invariant acoustic features** per segment).
- **+9.2 Percentage Point Accuracy Jump (Zero Leakage)** — track-level aggregation under **5-fold `StratifiedGroupKFold`** (grouped by `track_id`) lifts OOF accuracy from **77.5% → 86.7%** and Macro-F1 from **0.775 → 0.867**, with **97.0% Top-3 Accuracy**.
- **Diverse Soft-Voting Ensemble** — blends **RBF-kernel SVC**, **MLP Neural Network**, and **Extra Trees** (`weights=[2, 2, 1]`), outperforming every individual model family.
- **Automated Dataset Auditing** — SHA-256 + feature-vector deduplication drops 13 exact duplicate tracks and both tracks in conflicting-label pairs (`metal/metal.00058.wav` & `rock/rock.00016.wav`), while cleanly logging corrupt files (`jazz/jazz.00054.wav`).
- **Dark-Studio Streamlit-Only UI** — custom theme (`.streamlit/config.toml`), hero banner, crisp Model Card, active-view `st.segmented_control` navigation (instant, reliable rendering across all views), **Analyze Track** (Probabilities, Segment **Genre Timeline**, **Acoustic Fingerprint Radar** vs. genre average, **Waveform / Mel Spectrogram / HPSS Energy**), **Export Results** (Shareable PNG Card, Segment CSV & Developer JSON), **Batch Classifier**, **Model Evaluation** dashboard, and **Session History**.

---

## Benchmark Results (GTZAN — Deduplicated, Leakage-Free)

| Pipeline | Track OOF Accuracy | Track Macro-F1 | Top-3 Accuracy | Log Loss |
| :--- | :---: | :---: | :---: | :---: |
| **`ensemble_soft_vote` (v2 Winner)** | **86.71%** *(+9.20 pts)* | **0.8668** *(+0.092)* | **97.03%** | 0.540 |
| `svc_rbf` | 85.28% | 0.8529 | 96.93% | **0.483** |
| `mlp_neural_net` | 85.17% | 0.8515 | 96.73% | 0.508 |
| `hist_gradient_boosting` | 84.76% | 0.8477 | 96.11% | 0.487 |
| `extra_trees` | 79.24% | 0.7888 | 95.40% | 0.947 |
| `random_forest` | 78.83% | 0.7858 | 96.11% | 0.905 |
| *v1 Baseline (whole-track, 102 features)* | *77.51%* | *0.7749* | *—* | *—* |

- **Dataset**: **978** unique clean tracks (**9,780** 3-second segments) across 10 genres after removing 1 corrupt file (`jazz.00054.wav`), 13 exact duplicate tracks, and 2 conflicting-label rows (`metal.00058.wav` & `rock.00016.wav`).
- **Validation**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `track_id` so no two segments from the same track ever cross train/validation folds.
- **Per-Genre Highlights**: `Classical` **100% recall (0.971 F1)**, `Metal` **0.935 F1**, `Jazz` **0.915 F1**, `Blues` **0.868 F1**, `Pop` **0.862 F1**, `Country` **0.856 F1**, `Hiphop` **0.853 F1**, `Reggae` **0.827 F1**, `Disco` **0.806 F1** *(+0.133 vs v1)*, `Rock` **0.776 F1** *(+0.184 vs v1)*.

> Full structured metrics are saved in [`reports/metrics.json`](reports/metrics.json).

![Model Comparison](reports/model_comparison.png)

![Per-Genre F1 Scores](reports/per_class_f1.png)

![Confusion Matrix](reports/confusion_matrix.png)

---

## Live Studio UI Screenshots

Captured directly from the running Streamlit app (`http://localhost:8501`) analyzing `jazz.00010.wav`:

### Home Screen & Model Card

![GenreGennie v2 Home Screen](reports/ui_home.png)

### Prediction & Probability Distribution

![GenreGennie v2 Prediction](reports/ui_prediction.png)

### Segment-by-Segment Genre Timeline

![GenreGennie v2 Genre Timeline](reports/ui_timeline.png)

### Acoustic Fingerprint Radar vs. Genre Average

![GenreGennie v2 Acoustic Fingerprint](reports/ui_radar.png)

### Waveform, Mel Spectrogram & HPSS Energy

![GenreGennie v2 Audio Visuals](reports/ui_spectrogram.png)

### Model Evaluation Dashboard

![GenreGennie v2 Evaluation Dashboard](reports/ui_reports.png)

### Shareable Summary Card (Exported PNG)

![GenreGennie v2 Shareable Summary Card](reports/sample_share_card.png)

---

## Project Structure

```text
GenreGennie/
├── .github/workflows/ci.yml      # Ruff lint/format + pytest CI
├── .streamlit/config.toml        # Dark-studio Streamlit theme & server config
├── src/genregennie/
│   ├── config.py                 # Central paths, audio params, v2 158-feature schema
│   ├── features.py               # Single-STFT frame extraction, HPSS, segment slicing, hashing
│   ├── dataset.py                # Parallel extraction, track-level deduplication, caching, audit
│   ├── train.py                  # StratifiedGroupKFold CV, soft-voting ensemble, dark plots
│   └── predict.py                # Cached v2 bundle loader, segment soft voting, CLI
├── tests/                        # Unit & end-to-end pipeline tests
├── reports/                      # metrics.json, evaluation charts, and live UI screenshots
├── models/                       # Versioned joblib bundle (gitignored except .gitkeep)
├── data/                         # Local audio dataset & segment cache (gitignored)
├── app.py                        # Multi-tab dark-studio Streamlit web app
├── pyproject.toml                # Package metadata, CLI scripts, ruff & pytest config
├── requirements.txt              # Runtime dependencies
└── requirements-dev.txt          # Development & test dependencies
```

---

## Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/shreyar29/GenreGennie.git
cd GenreGennie

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt
pip install --no-deps -e .
```

### 2. Prepare Dataset (GTZAN)

Datasets and trained model binaries are intentionally excluded from Git. Download the GTZAN genre collection and place genre folders under:

```text
data/Data/genres_original/<genre>/<track>.wav
```

### 3. Train & Benchmark v2 Models

```bash
genregennie-train --data-dir data/Data/genres_original
# or:
python -m genregennie.train --data-dir data/Data/genres_original --n-jobs 4
```

Extracted 3-second segment features are cached in `data/segment_features_v2.csv`. Note: the trained `ensemble_soft_vote` bundle includes full-depth `ExtraTrees` trees (~454 MB uncompressed); pass `--models svc_rbf` for a lightweight (~3 MB) deployment bundle.

### 4. Predict via CLI

```bash
genregennie-predict path/to/song.wav
python -m genregennie.predict --json --top-k 3 song1.wav song2.mp3
```

Example output:

```text
classical.00000.wav -> CLASSICAL (99.4%) | consensus 10/10 | ~96 BPM | analyzed 30.0s | top-3: classical (99.4%), jazz (0.4%), rock (0.0%)
metal.00000.wav     -> METAL (99.0%)     | consensus 10/10 | ~123 BPM | analyzed 30.0s | top-3: metal (99.0%), hiphop (0.8%), pop (0.1%)
```

### 5. Launch the Streamlit Studio App

```bash
streamlit run app.py
```

---

## Testing & Code Quality

```bash
ruff check src tests app.py
ruff format --check src tests app.py
pytest
```

---

## License

MIT License — Copyright (c) 2025 Shreya R.
(Third-party audio datasets such as GTZAN remain subject to their original licensing terms and are not redistributed in this repository.)

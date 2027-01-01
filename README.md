# 🎵 GenreGennie

**End-to-end music genre classification pipeline** built with acoustic feature engineering (`librosa`), leakage-free cross-validation benchmarking (`scikit-learn`), a CLI inference tool, and an interactive **Streamlit** web application.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Highlights

- **Shared, versioned feature extraction (`genregennie_v1`)** — 102 acoustic features per track (20 MFCC mean/std, 20 delta MFCC mean/std, spectral centroid/bandwidth/rolloff/flatness, 7-band spectral contrast, ZCR, RMS energy, chroma summary, and tempo BPM) shared identically between training and inference.
- **Automated dataset auditing & leakage prevention** — computes SHA-256 hashes and feature-vector signatures to collapse exact duplicates, drops conflicting-label duplicate pairs (e.g., GTZAN's `metal.00058.wav` / `rock.00016.wav`), and logs corrupt files instead of silently swallowing errors.
- **Rigorous model benchmarking** — compares Random Forest, Extra Trees, RBF-kernel SVC (with `StandardScaler`), and HistGradientBoosting via **5-fold Stratified Cross-Validation**, reporting out-of-fold accuracy, Macro-F1, per-class metrics, and confusion matrices.
- **Versioned model bundles** — saves pipeline, feature schema, audio configuration, library versions, and metrics together (`models/genre_classifier.joblib`) with strict schema checks at inference time.
- **Production-ready CLI & Streamlit UI** — batch CLI predictions with `--json` output and non-zero exit codes on errors, plus an interactive web app with safe temp-file cleanup, probability distribution charts, waveform/Mel spectrogram visualization, and a live model card.
- **Quality & CI** — automated unit/integration tests (`pytest`), linting/formatting (`ruff`), and GitHub Actions workflow.

---

## Evaluation Results (GTZAN — Deduplicated, Leakage-Free)

Dataset audit (`data/Data/genres_original`):
- **994** audio files scanned (`blues.00000.wav`–`blues.00005.wav` absent in this copy)
- **1** corrupt file skipped & logged (`jazz/jazz.00054.wav`)
- **13** exact duplicate tracks removed (`disco`, `hiphop` ×2, `metal` ×7, `pop` ×2, `reggae`)
- **2** conflicting-label rows dropped (`metal/metal.00058.wav` & `rock/rock.00016.wav`)
- **978** clean unique tracks across 10 genres

### 5-Fold Stratified CV Benchmark

| Model | CV Accuracy (mean ± std) | CV Macro-F1 (mean ± std) |
| :--- | :---: | :---: |
| **`svc_rbf` (Selected)** | **77.51% ± 2.31%** | **0.7745 ± 0.0215** |
| `hist_gradient_boosting` | 75.46% ± 1.83% | 0.7542 ± 0.0162 |
| `extra_trees` | 75.25% ± 2.45% | 0.7477 ± 0.0246 |
| `random_forest` | 74.13% ± 1.68% | 0.7408 ± 0.0171 |

Out-of-fold evaluation of the selected **`svc_rbf`** pipeline across all **978** clean tracks: **77.51% accuracy** | **0.7749 Macro-F1** (strongest: `classical` F1 = `0.937`, `metal` F1 = `0.891`, `jazz` F1 = `0.836`; hardest: `rock` F1 = `0.592`, `disco` F1 = `0.673`).

![Model Comparison](reports/model_comparison.png)

![Confusion Matrix](reports/confusion_matrix.png)

> Full structured metrics are saved in [`reports/metrics.json`](reports/metrics.json).

---

## App Screenshots

Live captures of the running Streamlit app (`http://localhost:8501`) analyzing `classical.00000.wav`:

### Home Screen & Model Card

![GenreGennie Home Screen](reports/ui_home.png)

### Prediction & Probability Distribution

![GenreGennie Prediction and Probabilities](reports/ui_prediction.png)

### Waveform & Mel Spectrogram

![GenreGennie Waveform and Mel Spectrogram](reports/ui_spectrogram.png)

### Evaluation Reports View

![GenreGennie Evaluation Reports](reports/ui_reports.png)

---

## Project Structure

```text
GenreGennie/
├── .github/workflows/ci.yml      # Ruff lint/format + pytest CI
├── src/genregennie/
│   ├── config.py                 # Central paths, audio params, and feature schema
│   ├── features.py               # Validation, SHA-256 hashing, and 102-feature extraction
│   ├── dataset.py                # Auditing, deduplication, caching, and CSV loading
│   ├── train.py                  # Stratified CV benchmarking, plots, and bundle saving
│   └── predict.py                # Cached bundle loader, inference API, and CLI
├── tests/                        # Unit & end-to-end pipeline tests
├── reports/                      # metrics.json, confusion_matrix.png, model_comparison.png
├── models/                       # Serialized model bundle (gitignored except .gitkeep)
├── data/                         # Local audio dataset & feature cache (gitignored)
├── app.py                        # Interactive Streamlit web app
├── pyproject.toml                # Package metadata, CLI entrypoints, ruff & pytest config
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

Datasets and trained binaries are intentionally excluded from Git. Download the GTZAN genre collection (e.g., from Kaggle) and place genre subfolders under:

```text
data/Data/genres_original/<genre>/<track>.wav
```

### 3. Train & Benchmark Models

```bash
genregennie-train --data-dir data/Data/genres_original
# or:
python -m genregennie.train --data-dir data/Data/genres_original
```

Extracted features are cached in `data/extracted_features.csv` so subsequent experiments run in seconds. Pass `--force-recompute` to re-extract from audio files, or `--features-csv <path>` to benchmark an external precomputed CSV.

### 4. Predict via CLI

```bash
genregennie-predict path/to/song.wav
# Multiple files or JSON output:
python -m genregennie.predict --json --top-k 3 song1.wav song2.mp3
```

Example output:

```text
classical.00000.wav -> CLASSICAL (96.2%) | analyzed 30.0s | top-3: classical (96.2%), jazz (1.2%), blues (0.5%)
```

### 5. Launch the Streamlit Web App

```bash
streamlit run app.py
```

Supported formats: `.wav`, `.mp3`, `.flac`, `.ogg` (analyzes the first 30 seconds).

---

## Testing & Code Quality

```bash
ruff check src tests app.py
ruff format --check src tests app.py
pytest
```

---

## Note on Git History Size

If cloning an older revision that tracked the raw GTZAN audio files, the `.git/` history will still be ~1.2 GB even though `data/` and `models/*.joblib` are now ignored. To shrink the remote repository permanently (destructive history rewrite — coordinate with collaborators first), run `git filter-repo --path GenreGennie/data --path GenreGennie/models --path GenreGennie/__pycache__ --invert-paths` and force-push.

---

## License

MIT License — Copyright (c) 2025 Shreya R.
(Third-party audio datasets such as GTZAN remain subject to their original licensing terms and are not redistributed in this repository.)

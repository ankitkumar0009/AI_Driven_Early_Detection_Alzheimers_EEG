# AI-Driven Early Detection of Alzheimer's Disease Using EEG Signals

> **Research Prototype Notice:** This platform was developed for academic research and B.Tech capstone demonstration. Its outputs are experimental model results based on a research dataset. They are **not** a medical diagnosis, do not assess any individual's health, and must **not** be used to make medical decisions.

---

## Architecture Overview

- **Frontend (`frontend/`)**: React 19, TypeScript, Tailwind CSS, Framer Motion, Recharts, Lucide React, and Three.js (`NeuralBrain3D`), styled as a dark navy/blue glassmorphism healthcare AI dashboard.
- **Backend (`backend/`)**: FastAPI, Uvicorn, Pydantic v2, SQLAlchemy (SQLite by default, PostgreSQL-ready via `DATABASE_URL`), PyJWT authentication, and FPDF2 PDF report generation.
- **EEG & AI Core**:
  - **Loader & Validator (`backend/app/preprocessing/loader.py`)**: Supports `.csv`, `.txt`, `.edf`, `.set`, `.bdf`, and `.fif` recordings, checks 19-channel 10–20 montage, sampling rate, and missing values.
  - **9-Step Preprocessing (`backend/app/preprocessing/pipeline.py`)**: Imputes isolated NaNs, interpolates flat channels, applies 0.5–45 Hz zero-phase FIR bandpass, optional 50/60 Hz notch, average re-referencing, 250 Hz resampling, epoch windowing, and peak-to-peak artifact rejection.
  - **Feature Extraction (`backend/app/feature_extraction/extractor.py`)**: Time-domain stats, Hjorth parameters (`activity`, `mobility`, `complexity`), Welch PSD & relative band powers (Delta, Theta, Alpha, Beta, Gamma), band ratios (`theta/alpha`, `slow/fast`), spectral entropy, peak alpha frequency, permutation entropy, and Higuchi fractal dimension.
  - **Leakage-Aware ML & Deep Learning (`backend/app/ml/`, `backend/app/deep_learning/`)**: Participant-level holdout + `StratifiedGroupKFold` CV comparing `MajorityBaseline`, `LogisticRegression`, `RandomForest`, `SVM_RBF`, `GradientBoosting`, `SmallEEGCNN` (1D CNN), and `EEGCNNLSTM` (`CNN_LSTM`), plus RQ4 leakage inflation check and label-permutation / metadata-only sanity checks.
  - **Explainability (`backend/app/services/explainability.py`)**: SHAP attributions (`LinearExplainer` / `TreeExplainer` / perturbation fallback) and PyTorch gradient saliency aggregated by EEG channel and frequency band.

## Project Structure

```text
├── backend/
│   └── app/
│       ├── api/                 # FastAPI REST endpoints
│       ├── database/            # SQLAlchemy engine & ORM models (SQLite / PostgreSQL)
│       ├── deep_learning/       # PyTorch 1D CNN & CNN-LSTM models and training loop
│       ├── feature_extraction/  # Time, Hjorth, PSD, entropy & complexity extractors
│       ├── ml/                  # Participant-level splits, metrics & benchmark trainer
│       ├── preprocessing/       # MNE/CSV loaders, 9-step pipeline & synthetic generator
│       ├── schemas/             # Pydantic request/response schemas
│       ├── services/            # Auth, unified inference, SHAP explainability & PDF export
│       └── utils/               # Config loader, YAML hashing & constants
├── frontend/
│   └── src/
│       ├── charts/              # Recharts waveforms, PSD, band powers, ROC & SHAP charts
│       ├── components/          # Three.js cortical mesh & safety banner
│       ├── hooks/               # Authentication & profile hook
│       ├── layouts/             # Sidebar + glassmorphism dashboard shell
│       ├── pages/               # Dashboard, Upload/Preprocess, Features, Models, Predict, Experiments, Admin
│       └── services/            # Typed REST API client
├── configs/                     # YAML pipeline & experiment configurations
├── datasets/                    # Raw/interim (git-ignored), approved samples & split manifests
├── documentation/               # Research proposal PDF blueprint
├── experiments/                 # Experiment logs (JSON & CSV)
├── models/                      # Saved joblib bundle & PyTorch checkpoints
├── notebooks/                   # EDA & quality-control notebook
├── reports/                     # Evaluation metrics JSON & generated PDF reports
├── scripts/                     # PowerShell helper scripts
└── tests/                       # Unit & FastAPI integration tests
```

## REST API Endpoints

- `POST /api/upload` — Upload & validate `.csv`, `.txt`, `.edf`, `.set`, `.bdf`, or `.fif` EEG recording
- `POST /api/eeg/preprocess` — Run configurable 9-step preprocessing & return original/cleaned/noise traces
- `POST /api/eeg/features` — Extract band powers, PSD curve, and 19-channel feature table
- `POST /api/model/train` — Train & benchmark all ML and Deep Learning models with participant-level splits
- `POST /api/model/predict` — Run selected model + SHAP/saliency explainability
- `GET  /api/model/evaluation` — Participant-level CV & held-out test metrics, ROC curves, DL curves, RQ4 & sanity checks
- `GET  /api/experiments` & `GET /api/experiments/{id}/pdf` — Experiment history & PDF report download
- `GET  /api/dashboard/stats`, `GET /api/datasets`, `GET/PUT /api/settings`, `POST /api/auth/login`
- Interactive OpenAPI docs available at `http://127.0.0.1:8000/docs`

## Setup & Running Locally

### 1. Backend Setup

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m backend.app.cli     # Generates synthetic verification data, preprocesses, trains ML+DL, seeds DB
pytest -v                     # Runs unit & FastAPI integration tests
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup

```powershell
cd frontend
npm install
npm run build   # Production bundle served automatically by FastAPI at http://127.0.0.1:8000
# Or for hot-reload dev mode:
npm run dev     # Runs Vite dev server at http://127.0.0.1:5173 (proxied to :8000)
```

*(Default local academic demo login in Admin & Settings: `researcher` / `research123`.)*

## GitHub CI/CD, GitHub Pages & GHCR Deployment

Every push to `main` triggers [ci-and-deploy.yml](.github/workflows/ci-and-deploy.yml):
1. **`backend-tests`**: Runs `pytest -v` on Python 3.11.
2. **`build-and-deploy-pages`**: Builds `frontend/` and deploys it to GitHub Pages (`https://ankitkumar0009.github.io/AI_Driven_Early_Detection_Alzheimers_EEG/`). In your GitHub repository, ensure **Settings → Pages → Build and deployment → Source** is set to **GitHub Actions**.
3. **`publish-ghcr-image`**: Builds and publishes the multi-stage full-stack Docker image (`ghcr.io/ankitkumar0009/neurodetect-ai-eeg:latest`) directly inside GitHub Packages.


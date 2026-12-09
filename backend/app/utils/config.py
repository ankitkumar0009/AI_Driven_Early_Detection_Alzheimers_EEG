"""Configuration paths, YAML loading, and research safety constants."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
INTERIM_DIR = DATASETS_DIR / "interim"
SAMPLES_DIR = DATASETS_DIR / "samples"
SPLITS_DIR = DATASETS_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
UPLOADS_DIR = BACKEND_DIR / "uploads"

RESEARCH_NOTICE = (
    "Experimental research output. Not a medical diagnosis. "
    "Do not use for clinical decisions."
)

JWT_SECRET = os.environ.get("EEG_JWT_SECRET", "local-academic-eeg-research-secret-key")
JWT_ALGORITHM = "HS256"


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    with resolved.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def config_hash(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def load_all_configs(config_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    base = config_dir or CONFIGS_DIR
    return {
        "preprocessing": load_yaml(base / "preprocessing.yaml"),
        "features": load_yaml(base / "features.yaml"),
        "model_experiment": load_yaml(base / "model_experiment.yaml"),
    }

"""FastAPI REST API routes covering upload, preprocessing, features, ML/DL training, prediction, experiments, PDF export, and admin."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.database.models import (
    AnalysisHistory,
    AppSettings,
    DatasetRecord,
    ExperimentRun,
    UploadedRecording,
    User,
)
from backend.app.database.session import get_db
from backend.app.ml.trainer import run_training_pipeline
from backend.app.preprocessing.loader import (
    SUPPORTED_EXTENSIONS,
    discover_dataset,
    read_raw_eeg,
    validate_recording,
)
from backend.app.preprocessing.pipeline import _build_signal_comparison_traces, preprocess_raw
from backend.app.preprocessing.synthetic import generate_synthetic_dataset
from backend.app.schemas.api_schemas import (
    LoginRequest,
    PredictRequest,
    RecordingSourceRequest,
    SettingsUpdateRequest,
    TrainRequest,
)
from backend.app.services.auth import (
    create_access_token,
    get_current_user_optional,
    verify_password,
)
from backend.app.services.inference import EEGPlatformService
from backend.app.services.pdf_report import generate_experiment_pdf
from backend.app.utils.config import (
    EXPERIMENTS_DIR,
    INTERIM_DIR,
    MODELS_DIR,
    RAW_DIR,
    REPORTS_DIR,
    RESEARCH_NOTICE,
    SAMPLES_DIR,
    UPLOADS_DIR,
    load_all_configs,
)

router = APIRouter(prefix="/api")
service = EEGPlatformService()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _resolve_recording_path(
    recording_id: str | None,
    sample_id: str | None,
    db: Session,
) -> tuple[Path, str, str]:
    """Resolve an uploaded recording_id or approved sample_id safely."""
    if recording_id:
        rec = db.query(UploadedRecording).filter(UploadedRecording.recording_id == recording_id).first()
        if not rec or not Path(rec.stored_path).exists():
            raise HTTPException(status_code=404, detail="Uploaded recording not found.")
        return Path(rec.stored_path), rec.filename, "upload"

    if sample_id:
        clean_id = Path(sample_id).name
        if clean_id != sample_id:
            raise HTTPException(status_code=400, detail="Invalid sample identifier.")
        target = (SAMPLES_DIR / clean_id).resolve()
        if not target.exists() or target.parent != SAMPLES_DIR.resolve():
            raise HTTPException(status_code=404, detail="Approved sample not found.")
        return target, clean_id, "sample"

    raise HTTPException(status_code=400, detail="Provide either recording_id or sample_id.")


async def _save_temp_upload(upload: UploadFile) -> tuple[Path, str]:
    filename = Path(upload.filename or "upload.edf").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )
    content = await upload.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 25 MB limit.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    rec_id = f"rec-{uuid.uuid4().hex[:12]}"
    dest = UPLOADS_DIR / f"{rec_id}{suffix}"
    dest.write_bytes(content)
    return dest, rec_id


@router.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": service.bundle is not None,
        "model_version": service.bundle["model_version"] if service.bundle else "untrained",
        "selected_model": service.bundle["model_name"] if service.bundle else None,
        "available_models": service.available_models(),
        "notice": RESEARCH_NOTICE,
    }


@router.post("/auth/login")
def login(req: LoginRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    user = db.query(User).filter(User.username == req.username).first()
    if not user or not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_access_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user.username,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role,
        },
        "notice": RESEARCH_NOTICE,
    }


@router.get("/auth/me")
def get_me(user: User | None = Depends(get_current_user_optional)) -> dict[str, Any]:
    if not user:
        return {
            "authenticated": False,
            "user": {
                "username": "guest_researcher",
                "full_name": "Guest Academic Reviewer",
                "role": "viewer",
            },
            "notice": RESEARCH_NOTICE,
        }
    return {
        "authenticated": True,
        "user": {
            "username": user.username,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role,
        },
        "notice": RESEARCH_NOTICE,
    }


@router.get("/samples")
def list_samples() -> dict[str, Any]:
    items = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                if p.name.upper().startswith("S033"):
                    desc = "PhysioNet EEGMMIDB public EEG recording (S033R02, 160 Hz, 64 ch -> 19-ch 10-20 subset)"
                elif p.name.startswith("ds004504_"):
                    desc = "OpenNeuro ds004504 (CC0) real 19-ch resting-state EEG excerpt"
                else:
                    desc = "Approved de-identified synthetic demo EEG sample"
                items.append(
                    {
                        "sample_id": p.name,
                        "format": p.suffix.lower(),
                        "size_kb": round(p.stat().st_size / 1024.0, 1),
                        "description": desc,
                    }
                )
    return {"samples": items, "notice": RESEARCH_NOTICE}


@router.post("/upload")
async def upload_eeg(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    dest, rec_id = await _save_temp_upload(file)
    cfg = load_all_configs()["preprocessing"]
    val = validate_recording(dest, cfg)
    if not val["valid"]:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="; ".join(val["errors"]))

    filename = Path(file.filename or dest.name).name
    rec = UploadedRecording(
        recording_id=rec_id,
        filename=filename,
        file_format=val["format"],
        stored_path=str(dest),
        sfreq=float(val["sfreq"] or 250.0),
        n_channels=int(val["n_channels"]),
        channels_json=json.dumps(val["channels"]),
        duration_s=float(val["duration_s"]),
        qc_valid=bool(val["valid"]),
        warnings_json=json.dumps(val["warnings"]),
    )
    db.add(rec)
    db.commit()

    # Build quick waveform preview
    raw = read_raw_eeg(dest, preload=True, default_sfreq=float(val["sfreq"] or 250.0))
    raw_data = raw.get_data()
    traces = _build_signal_comparison_traces(
        raw_data, float(raw.info["sfreq"]), raw_data, float(raw.info["sfreq"]), list(raw.ch_names)
    )

    return {
        "recording_id": rec_id,
        "filename": filename,
        "validation": val,
        "traces": traces,
        "notice": RESEARCH_NOTICE,
    }


@router.post("/eeg/preprocess")
def preprocess_eeg_endpoint(
    req: RecordingSourceRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    path, name, source_type = _resolve_recording_path(req.recording_id, req.sample_id, db)
    settings_row = db.query(AppSettings).filter(AppSettings.id == 1).first()
    overrides = {
        "l_freq": req.l_freq if req.l_freq is not None else (settings_row.bandpass_l_freq if settings_row else None),
        "h_freq": req.h_freq if req.h_freq is not None else (settings_row.bandpass_h_freq if settings_row else None),
        "notch_enabled": req.notch_enabled if req.notch_enabled is not None else (settings_row.notch_enabled if settings_row else None),
        "notch_freq": req.notch_freq if req.notch_freq is not None else (settings_row.notch_freq if settings_row else None),
        "epoch_length_s": req.epoch_length_s if req.epoch_length_s is not None else (settings_row.epoch_length_s if settings_row else None),
        "peak_to_peak_uv": req.peak_to_peak_uv if req.peak_to_peak_uv is not None else (settings_row.peak_to_peak_uv if settings_row else None),
    }
    try:
        res = service.preprocess_only(path, overrides=overrides)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": name, "source_type": source_type, **res}


@router.post("/eeg/features")
def extract_features_endpoint(
    req: RecordingSourceRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    path, name, source_type = _resolve_recording_path(req.recording_id, req.sample_id, db)
    try:
        res = service.extract_features_only(path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": name, "source_type": source_type, **res}


@router.post("/model/train")
def train_models_endpoint(
    req: TrainRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    from backend.app.preprocessing.pipeline import run_batch_preprocessing

    cfg = load_all_configs()["preprocessing"]
    if not (RAW_DIR / "participants.tsv").exists():
        generate_synthetic_dataset(raw_dir=RAW_DIR, samples_dir=SAMPLES_DIR, n_per_class=12)

    run_batch_preprocessing(RAW_DIR, INTERIM_DIR, cfg)
    results = run_training_pipeline(
        interim_dir=INTERIM_DIR,
        include_deep_learning=req.include_deep_learning,
        dl_epochs=req.epochs,
        n_splits_override=req.n_splits,
        seed_override=req.seed,
    )
    service.reload()

    db.add(
        ExperimentRun(
            experiment_id=results["experiment_id"],
            dataset_name=results["dataset_version"],
            preproc_config_hash=results["preproc_config_hash"],
            split_strategy=results["split_strategy"],
            selected_model=results["selected_model"],
            metrics_json=json.dumps(results["models"]),
            rq4_json=json.dumps(results["rq4_leakage_comparison"]),
            sanity_json=json.dumps(results["sanity_checks"]),
            notes="Triggered via API",
        )
    )
    db.commit()

    return {"status": "completed", "evaluation": results, "notice": RESEARCH_NOTICE}


@router.post("/model/predict")
def predict_endpoint(
    req: PredictRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    path, name, source_type = _resolve_recording_path(req.recording_id, req.sample_id, db)
    settings_row = db.query(AppSettings).filter(AppSettings.id == 1).first()
    requested_model = (
        req.model_name
        if req.model_name and req.model_name != "auto"
        else (settings_row.active_model_name if settings_row else None)
    )

    try:
        res = service.predict_and_explain(path, model_name=requested_model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    db.add(
        AnalysisHistory(
            recording_name=name,
            source_type=source_type,
            model_version=f"{res['model_used']} ({res['model_version']})",
            predicted_class=res["output"]["predicted_class"],
            model_score=float(res["output"]["model_score"]),
            calibrated_confidence=res["output"]["calibrated_confidence"],
            n_epochs_used=int(res["n_epochs_used"]),
            explainability_json=json.dumps(res["explainability"]),
        )
    )
    db.commit()

    return {"filename": name, "source_type": source_type, **res}


@router.get("/model/evaluation")
def get_evaluation() -> dict[str, Any]:
    eval_path = REPORTS_DIR / "evaluation_metrics.json"
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation metrics not found. Run training first.")
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    data["notice"] = RESEARCH_NOTICE
    return data


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(ExperimentRun).order_by(ExperimentRun.id.desc()).limit(50).all()
    db_runs = [
        {
            "experiment_id": r.experiment_id,
            "timestamp_utc": r.created_at.isoformat(),
            "dataset_name": r.dataset_name,
            "preproc_config_hash": r.preproc_config_hash,
            "split_strategy": r.split_strategy,
            "selected_model": r.selected_model,
            "models": json.loads(r.metrics_json),
            "rq4": json.loads(r.rq4_json),
            "sanity": json.loads(r.sanity_json),
            "notes": r.notes,
        }
        for r in rows
    ]

    # Also include flat CSV/JSON log entries if DB has none yet
    eval_path = REPORTS_DIR / "evaluation_metrics.json"
    if not db_runs and eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        db_runs.append(
            {
                "experiment_id": ev.get("experiment_id", "EXP-LATEST"),
                "timestamp_utc": ev.get("timestamp_utc"),
                "dataset_name": ev.get("dataset_version"),
                "preproc_config_hash": ev.get("preproc_config_hash"),
                "split_strategy": ev.get("split_strategy"),
                "selected_model": ev.get("selected_model"),
                "models": ev.get("models", {}),
                "rq4": ev.get("rq4_leakage_comparison", {}),
                "sanity": ev.get("sanity_checks", {}),
                "notes": "Loaded from reports/evaluation_metrics.json",
            }
        )

    return {"experiments": db_runs, "notice": RESEARCH_NOTICE}


@router.get("/experiments/{experiment_id}/pdf")
def download_experiment_pdf(experiment_id: str, db: Session = Depends(get_db)) -> FileResponse:
    run = db.query(ExperimentRun).filter(ExperimentRun.experiment_id == experiment_id).first()
    if run:
        eval_payload = {
            "experiment_id": run.experiment_id,
            "timestamp_utc": run.created_at.isoformat(),
            "dataset_version": run.dataset_name,
            "preproc_config_hash": run.preproc_config_hash,
            "split_strategy": run.split_strategy,
            "selected_model": run.selected_model,
            "models": json.loads(run.metrics_json),
            "rq4_leakage_comparison": json.loads(run.rq4_json),
            "sanity_checks": json.loads(run.sanity_json),
        }
    else:
        eval_path = REPORTS_DIR / "evaluation_metrics.json"
        if not eval_path.exists():
            raise HTTPException(status_code=404, detail="No evaluation data available for PDF report.")
        eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))

    pdf_path = generate_experiment_pdf(eval_payload)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{experiment_id}_eeg_report.pdf",
    )


@router.get("/dashboard/stats")
def dashboard_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    eval_path = REPORTS_DIR / "evaluation_metrics.json"
    evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

    history_rows = db.query(AnalysisHistory).order_by(AnalysisHistory.id.desc()).limit(10).all()
    recent_history = [
        {
            "id": h.id,
            "recording_name": h.recording_name,
            "source_type": h.source_type,
            "model_version": h.model_version,
            "predicted_class": h.predicted_class,
            "model_score": h.model_score,
            "n_epochs_used": h.n_epochs_used,
            "created_at": h.created_at.isoformat(),
        }
        for h in history_rows
    ]

    inv = discover_dataset(RAW_DIR)
    total_recordings = int(len(inv)) + db.query(UploadedRecording).count()

    return {
        "total_recordings_processed": total_recordings,
        "dataset_recordings": int(len(inv)),
        "uploaded_recordings": db.query(UploadedRecording).count(),
        "n_participants": evaluation["n_participants"] if evaluation else (int(inv["participant_id"].nunique()) if not inv.empty else 0),
        "available_classes": evaluation["classes"] if evaluation else ["CN", "AD"],
        "participant_class_counts": evaluation["participant_class_counts"] if evaluation else {},
        "model_training_status": "Trained & Ready" if service.bundle is not None else "Not Trained",
        "selected_model": evaluation["selected_model"] if evaluation else None,
        "model_version": service.bundle["model_version"] if service.bundle else None,
        "available_models": service.available_models(),
        "latest_evaluation": evaluation,
        "recent_analysis_history": recent_history,
        "notice": RESEARCH_NOTICE,
    }


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)) -> dict[str, Any]:
    inv = discover_dataset(RAW_DIR)
    rows = db.query(DatasetRecord).all()
    return {
        "active_raw_dir": str(RAW_DIR),
        "discovered_recordings": int(len(inv)),
        "discovered_participants": int(inv["participant_id"].nunique()) if not inv.empty else 0,
        "registered_datasets": [
            {
                "name": d.name,
                "source": d.source,
                "n_participants": d.n_participants,
                "n_recordings": d.n_recordings,
                "classes": json.loads(d.classes_json),
                "sfreq": d.sfreq,
                "is_synthetic": d.is_synthetic,
            }
            for d in rows
        ],
        "notice": RESEARCH_NOTICE,
    }


@router.get("/settings")
def get_settings(db: Session = Depends(get_db)) -> dict[str, Any]:
    s = db.query(AppSettings).filter(AppSettings.id == 1).first()
    if not s:
        s = AppSettings(id=1)
        db.add(s)
        db.commit()
        db.refresh(s)
    return {
        "active_model_name": s.active_model_name,
        "bandpass_l_freq": s.bandpass_l_freq,
        "bandpass_h_freq": s.bandpass_h_freq,
        "notch_enabled": s.notch_enabled,
        "notch_freq": s.notch_freq,
        "epoch_length_s": s.epoch_length_s,
        "epoch_step_s": s.epoch_step_s,
        "peak_to_peak_uv": s.peak_to_peak_uv,
        "aggregation_rule": s.aggregation_rule,
        "available_models": ["auto", *service.available_models()],
        "notice": RESEARCH_NOTICE,
    }


@router.put("/settings")
def update_settings(req: SettingsUpdateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    s = db.query(AppSettings).filter(AppSettings.id == 1).first()
    if not s:
        s = AppSettings(id=1)
        db.add(s)
    s.active_model_name = req.active_model_name
    s.bandpass_l_freq = req.bandpass_l_freq
    s.bandpass_h_freq = req.bandpass_h_freq
    s.notch_enabled = req.notch_enabled
    s.notch_freq = req.notch_freq
    s.epoch_length_s = req.epoch_length_s
    s.epoch_step_s = req.epoch_step_s
    s.peak_to_peak_uv = req.peak_to_peak_uv
    s.aggregation_rule = req.aggregation_rule
    s.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"status": "updated", "notice": RESEARCH_NOTICE}

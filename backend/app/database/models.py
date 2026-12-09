"""SQLAlchemy ORM models for users, datasets, uploads, experiments, analyses, and settings."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(32), default="researcher")
    hashed_password: Mapped[str] = mapped_column(String(256))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    source: Mapped[str] = mapped_column(String(256))
    n_participants: Mapped[int] = mapped_column(Integer, default=0)
    n_recordings: Mapped[int] = mapped_column(Integer, default=0)
    classes_json: Mapped[str] = mapped_column(Text, default="[]")
    sfreq: Mapped[float] = mapped_column(Float, default=250.0)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class UploadedRecording(Base):
    __tablename__ = "uploaded_recordings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    recording_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    filename: Mapped[str] = mapped_column(String(256))
    file_format: Mapped[str] = mapped_column(String(16))
    stored_path: Mapped[str] = mapped_column(String(512))
    sfreq: Mapped[float] = mapped_column(Float, default=250.0)
    n_channels: Mapped[int] = mapped_column(Integer, default=0)
    channels_json: Mapped[str] = mapped_column(Text, default="[]")
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    qc_valid: Mapped[bool] = mapped_column(Boolean, default=True)
    warnings_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    experiment_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    dataset_name: Mapped[str] = mapped_column(String(128))
    preproc_config_hash: Mapped[str] = mapped_column(String(32))
    split_strategy: Mapped[str] = mapped_column(String(64))
    selected_model: Mapped[str] = mapped_column(String(64))
    metrics_json: Mapped[str] = mapped_column(Text)
    rq4_json: Mapped[str] = mapped_column(Text, default="{}")
    sanity_json: Mapped[str] = mapped_column(Text, default="{}")
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AnalysisHistory(Base):
    __tablename__ = "analysis_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    recording_name: Mapped[str] = mapped_column(String(256))
    source_type: Mapped[str] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(64))
    predicted_class: Mapped[str] = mapped_column(String(32))
    model_score: Mapped[float] = mapped_column(Float)
    calibrated_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_epochs_used: Mapped[int] = mapped_column(Integer, default=0)
    explainability_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AppSettings(Base):
    __tablename__ = "app_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    active_model_name: Mapped[str] = mapped_column(String(64), default="auto")
    bandpass_l_freq: Mapped[float] = mapped_column(Float, default=0.5)
    bandpass_h_freq: Mapped[float] = mapped_column(Float, default=45.0)
    notch_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    notch_freq: Mapped[float] = mapped_column(Float, default=50.0)
    epoch_length_s: Mapped[float] = mapped_column(Float, default=4.0)
    epoch_step_s: Mapped[float] = mapped_column(Float, default=2.0)
    peak_to_peak_uv: Mapped[float] = mapped_column(Float, default=150.0)
    aggregation_rule: Mapped[str] = mapped_column(String(32), default="mean_probability")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

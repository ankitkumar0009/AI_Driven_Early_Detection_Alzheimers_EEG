"""Pydantic request and response schemas for the FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class RecordingSourceRequest(BaseModel):
    recording_id: str | None = None
    sample_id: str | None = None
    l_freq: float | None = Field(default=None, ge=0.1, le=20.0)
    h_freq: float | None = Field(default=None, ge=10.0, le=100.0)
    notch_enabled: bool | None = None
    notch_freq: float | None = Field(default=None, ge=45.0, le=65.0)
    epoch_length_s: float | None = Field(default=None, ge=1.0, le=12.0)
    peak_to_peak_uv: float | None = Field(default=None, ge=25.0, le=500.0)


class PredictRequest(BaseModel):
    recording_id: str | None = None
    sample_id: str | None = None
    model_name: str | None = None


class TrainRequest(BaseModel):
    include_deep_learning: bool = True
    epochs: int = Field(default=20, ge=5, le=100)
    n_splits: int = Field(default=5, ge=2, le=10)
    seed: int = 42


class SettingsUpdateRequest(BaseModel):
    active_model_name: str = "auto"
    bandpass_l_freq: float = Field(default=0.5, ge=0.1, le=10.0)
    bandpass_h_freq: float = Field(default=45.0, ge=20.0, le=80.0)
    notch_enabled: bool = False
    notch_freq: float = Field(default=50.0, ge=45.0, le=65.0)
    epoch_length_s: float = Field(default=4.0, ge=1.0, le=10.0)
    epoch_step_s: float = Field(default=2.0, ge=0.5, le=8.0)
    peak_to_peak_uv: float = Field(default=150.0, ge=50.0, le=500.0)
    aggregation_rule: str = "mean_probability"


class StandardErrorResponse(BaseModel):
    detail: str
    notice: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    available_models: list[str]
    notice: str
    extra: dict[str, Any] = {}

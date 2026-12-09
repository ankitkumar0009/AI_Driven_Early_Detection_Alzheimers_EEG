"""End-to-end FastAPI integration tests covering all REST APIs, ML/DL prediction, SHAP, and PDF export."""

import io
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.utils.config import RESEARCH_NOTICE, SAMPLES_DIR


def test_fastapi_full_workflow_and_endpoints() -> None:
    with TestClient(app) as client:
        # 1. Health & Auth
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True
        assert h.json()["notice"] == RESEARCH_NOTICE

        login = client.post("/api/auth/login", json={"username": "researcher", "password": "research123"})
        assert login.status_code == 200
        token = login.json()["access_token"]
        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["authenticated"] is True

        # 2. Dashboard stats, samples, datasets, settings
        stats = client.get("/api/dashboard/stats")
        assert stats.status_code == 200
        assert stats.json()["n_participants"] >= 20

        samples = client.get("/api/samples")
        assert samples.status_code == 200
        sample_list = samples.json()["samples"]
        assert len(sample_list) >= 2
        sample_id = sample_list[0]["sample_id"]

        # 3. Upload valid CSV sample + reject invalid file
        csv_sample = SAMPLES_DIR / "demo_sample_ad_16s.csv"
        with csv_sample.open("rb") as fh:
            up_ok = client.post("/api/upload", files={"file": (csv_sample.name, fh, "text/csv")})
        assert up_ok.status_code == 200
        rec_id = up_ok.json()["recording_id"]

        up_bad = client.post("/api/upload", files={"file": ("bad.xyz", io.BytesIO(b"bad"), "application/octet-stream")})
        assert up_bad.status_code == 400

        # 4. Preprocess & Extract Features
        pp = client.post("/api/eeg/preprocess", json={"recording_id": rec_id})
        assert pp.status_code == 200
        assert pp.json()["qc"]["retained_epochs"] > 0

        feat = client.post("/api/eeg/features", json={"sample_id": sample_id})
        assert feat.status_code == 200
        assert len(feat.json()["band_powers"]) == 5
        assert len(feat.json()["channel_table"]) == 19

        # 5. Predict & Explain (Classical + CNN_LSTM)
        pred_auto = client.post("/api/model/predict", json={"sample_id": sample_id})
        assert pred_auto.status_code == 200
        pj = pred_auto.json()
        assert pj["notice"] == RESEARCH_NOTICE
        assert len(pj["explainability"]["top_features"]) > 0

        pred_dl = client.post("/api/model/predict", json={"sample_id": sample_id, "model_name": "CNN_LSTM"})
        assert pred_dl.status_code == 200
        assert pred_dl.json()["model_used"] == "CNN_LSTM"

        # 6. Evaluation, Experiments & PDF export
        ev = client.get("/api/model/evaluation")
        assert ev.status_code == 200
        assert "SmallEEGCNN" in ev.json()["models"]
        assert "CNN_LSTM" in ev.json()["models"]

        exps = client.get("/api/experiments")
        assert exps.status_code == 200
        exp_id = exps.json()["experiments"][0]["experiment_id"]

        pdf = client.get(f"/api/experiments/{exp_id}/pdf")
        assert pdf.status_code == 200
        assert pdf.content[:4] == b"%PDF"

        # 7. Settings persistence affects default prediction model
        upd = client.put(
            "/api/settings",
            json={
                "active_model_name": "RandomForest",
                "bandpass_l_freq": 0.5,
                "bandpass_h_freq": 45.0,
                "notch_enabled": False,
                "notch_freq": 50.0,
                "epoch_length_s": 4.0,
                "epoch_step_s": 2.0,
                "peak_to_peak_uv": 150.0,
                "aggregation_rule": "mean_probability",
            },
        )
        assert upd.status_code == 200
        pred_rf = client.post("/api/model/predict", json={"sample_id": sample_id})
        assert pred_rf.status_code == 200
        assert pred_rf.json()["model_used"] == "RandomForest"
        # Restore auto setting
        client.put(
            "/api/settings",
            json={
                "active_model_name": "auto",
                "bandpass_l_freq": 0.5,
                "bandpass_h_freq": 45.0,
                "notch_enabled": False,
                "notch_freq": 50.0,
                "epoch_length_s": 4.0,
                "epoch_step_s": 2.0,
                "peak_to_peak_uv": 150.0,
                "aggregation_rule": "mean_probability",
            },
        )

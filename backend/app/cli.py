"""CLI runner to initialize synthetic verification data, preprocess, train ML/DL models, and seed DB."""

from __future__ import annotations

import json

from backend.app.database.models import DatasetRecord, ExperimentRun
from backend.app.database.session import Base, SessionLocal, engine
from backend.app.ml.trainer import run_training_pipeline
from backend.app.preprocessing.loader import discover_dataset
from backend.app.preprocessing.pipeline import run_batch_preprocessing
from backend.app.preprocessing.synthetic import generate_synthetic_dataset
from backend.app.services.auth import seed_defaults
from backend.app.utils.config import INTERIM_DIR, RAW_DIR, SAMPLES_DIR, load_all_configs


def bootstrap_all() -> dict:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_defaults(db)
        if not (RAW_DIR / "participants.tsv").exists():
            generate_synthetic_dataset(raw_dir=RAW_DIR, samples_dir=SAMPLES_DIR, n_per_class=12)

        cfg = load_all_configs()["preprocessing"]
        run_batch_preprocessing(RAW_DIR, INTERIM_DIR, cfg)
        results = run_training_pipeline(interim_dir=INTERIM_DIR, include_deep_learning=True, dl_epochs=None)

        inv = discover_dataset(RAW_DIR)
        is_synthetic = "SYNTHETIC" in results["dataset_version"]
        if not db.query(DatasetRecord).filter(DatasetRecord.name == results["dataset_version"]).first():
            db.add(
                DatasetRecord(
                    name=results["dataset_version"],
                    source=(
                        "Local Synthetic BIDS Verification Generator (Demo Only)"
                        if is_synthetic
                        else "https://openneuro.org/datasets/ds004504 (CC0)"
                    ),
                    n_participants=results["n_participants"],
                    n_recordings=int(len(inv)),
                    classes_json=json.dumps(results["classes"]),
                    sfreq=float(cfg.get("sampling_rate_target", 250.0)),
                    is_synthetic=is_synthetic,
                )
            )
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
                notes="Initial full ML + Deep Learning benchmark run",
            )
        )
        db.commit()
        return results
    finally:
        db.close()


if __name__ == "__main__":
    res = bootstrap_all()
    print(
        f"Bootstrap complete: {res['experiment_id']} | "
        f"Selected={res['selected_model']} | "
        f"Models={list(res['models'].keys())}"
    )

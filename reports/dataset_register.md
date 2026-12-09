# Dataset Register (Section 10.3)

| Field | Record |
| :--- | :--- |
| **Dataset name and source** | OpenNeuro ds004504 (Miltiadous et al., 2023) — primary target; plus local synthetic EEG generator for pipeline verification and offline testing |
| **Access date and licence** | Verify CC0 / OpenNeuro licence on official dataset page (`https://openneuro.org/datasets/ds004504`) before publishing results |
| **Label definitions** | `AD`: Alzheimer's disease; `FTD`: Frontotemporal dementia (optional multi-class); `CN`: Cognitively normal control. Primary binary task: `AD` (positive) vs. `CN` (negative). |
| **Participant count** | TBD after downloading `participants.tsv` from ds004504 (do not hardcode unverified counts) |
| **Recording count and duration** | TBD after running `python -m src.data_validation` |
| **Channels and sampling rate** | Standard 19-channel 10-20 montage (`Fp1..O2`), native 500 Hz (ds004504), resampled to 250 Hz in pipeline |
| **Exclusions and missing values** | Logged automatically by `src/data_validation.py` into `reports/data_quality.html` and `reports/data_quality.json` |
| **Data split strategy** | Participant-level `StratifiedGroupKFold` (5 folds) + isolated held-out test set where applicable; verified by `tests/test_splits.py` |
| **Demographics (age, sex) by class** | Recorded during EDA (`notebooks/01_eda_and_qc.ipynb`) and tested via metadata-only confound sanity check |
| **Clinical scores (e.g., MMSE)** | Analysis only (if present in `participants.tsv`); **never** used as a model input feature |
| **Recording device / site / session** | Checked during EDA for confounding with class |

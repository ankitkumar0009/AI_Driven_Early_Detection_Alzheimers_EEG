# Dataset Register (Section 10.3)

| Field | Record |
| :--- | :--- |
| **Dataset name and source** | OpenNeuro `ds004504` (Miltiadous et al., 2023) — `https://openneuro.org/datasets/ds004504` |
| **Access date and licence** | Accessed 2026-12-09 · Licence: **CC0** (per `dataset_description.json`) |
| **Label definitions** | `A` -> `AD` (Alzheimer's disease), `C` -> `CN` (cognitively normal control), `F` -> `FTD` (frontotemporal dementia). Primary binary task: `AD` (positive) vs. `CN` (negative). |
| **Participant count** | 88 total participants (`36 AD`, `29 CN`, `23 FTD`); 65 participants in primary binary (`AD` vs `CN`) task |
| **Recording count and duration** | 88 resting-state eyes-closed `.set` recordings (~10–13 min each; capped at up to 120 cleaned 4 s epochs per recording to prevent duration bias) |
| **Channels and sampling rate** | Standard 19-channel 10–20 montage (`Fp1..O2`), native `500.0 Hz`, resampled to `250.0 Hz` in preprocessing |
| **Exclusions and missing values** | Logged automatically in `reports/preprocessing_qc.json` |
| **Data split strategy** | 20% participant-level held-out test set + 5-fold participant-level `StratifiedGroupKFold` CV (`datasets/splits/`) |
| **Demographics (age, sex) by class** | Recorded in `participants.tsv` and checked via metadata-only confound sanity check |
| **Clinical scores (MMSE)** | Recorded in `participants.tsv` for analysis only; **never** used as a model input feature |
| **Recording device / site / session** | Single-site routine clinical EEG protocol documented by Miltiadous et al. (2023) |

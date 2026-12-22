# Project Progress

Last updated: 22 December 2026. Current status: **Stages 1–10 implemented, executed, and verified on validation (`2019`); `2020–2021` test split remains frozen and untouched.**

## Completed
- [x] **Workspace Inspection & Reconciliation (Stage 1):** Verified two raw Kathmandu CSVs in `data/raw/`, preserved `scripts/audit_mirrors.py` from `audit_data.py`, and logged workspace discrepancies in `docs/WORKSPACE_DISCOVERY.md`.
- [x] **Project Structure & Environment (Stage 2):** Created `src/`, `scripts/`, `configs/`, `outputs/`, `tests/`, `docs/`, `.github/workflows/ci.yml`, `pyproject.toml`, `.gitignore`, `.venv` (Python 3.13.3), and pinned `requirements.txt`.
- [x] **Data Audit (Stage 3):** Implemented and executed `scripts/run_audit.py` -> generated `outputs/reports/data_audit.md`, `outputs/reports/data_audit.json`, and 4 diagnostic figures in `outputs/figures/`. Both `phora_durbar` and `embassy` passed the 2018–2020 ≥ 75% valid coverage gate.
- [x] **Data Provenance (Stage 4):** Created `DATASET_CARD.md` documenting schema, SHA-256 checksums, `-999` sentinels, isolated `985.0` saturation spikes, cross-station correlation, and unverified-live CC BY-SA caveat.
- [x] **Data Engineering Pipeline (Stage 5):** Implemented and executed `scripts/run_ingest.py` -> created `data/interim/all_parameters_standardized.parquet`, `data/processed/pm25_hourly.parquet` (preserving `NaN`s), and `data/processed/kathmandu_aq.duckdb` with analytic views.
- [x] **Time-Series Validation & Leakage Guards (Stage 6):** Implemented `src/evaluation/validation.py` and `src/features/engineering.py` with chronological split verification and future-perturbation invariance tests.
- [x] **Stage 1 Baselines on 2019 Validation (Stage 7):** Executed `scripts/run_baselines.py` across 7 models on both `phora_durbar` (`n_eval=334`) and `embassy` (`n_eval=328`); saved `outputs/metrics/baselines_val_2019_*.csv`.
- [x] **Stage 8 Experimental Framework & Validation Pilot (Stage 8):** Implemented causal imputers (`none`, `ffill`, `causal_interp`, `train_hour_month_median`, `knn`), controlled outage injector (`natural`, `mcar_10pct`, `mcar_30pct`, `blocks_24_72h`, `outage_7d`), drift/error/scheduled retraining (`never`, `monthly`, `error_triggered`, `drift_triggered` via River `ADWIN`), and Split Conformal / Adaptive Conformal Inference (`ACI`). Executed 80-replay pilot (`scripts/run_experiments.py --mode pilot --station phora_durbar`) and generated diagnostic figures.
- [x] **Automated Test Suite (Stages 9–10):** 12/12 pytest tests passing (data audit, ingestion, DuckDB, synthetic CI core, chronological split checks, future-perturbation invariance, outage truth-preservation, ACI updates, and replay smoke test).

## Pending (Next Research Phase)
- [ ] Run multi-seed full validation (`python scripts/run_experiments.py --mode full_val` on both `phora_durbar` and `embassy`) and tune `error_triggered` threshold on 2019 validation.
- [ ] Freeze configuration and execute the **single** held-out `2020–2021` test evaluation (`eval_split="test"`), including paired weekly block bootstrap significance tests.
- [ ] Complete full literature review of cited papers before academic write-up.
- [ ] Optional: add Streamlit interactive exploration dashboard and Docker packaging.

## Verified Experimental Results (2019 Validation Only; Test Split Untouched)

### Stage 1 Baselines (`outputs/metrics/baselines_val_2019_phora_durbar.csv`, `n_eval=334`)
| Model | MAE | RMSE | Mean Pinball Loss | Raw 90% Coverage | Mean Width | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| `random_forest_ffill` | 18.28 | 27.18 | **4.9585** | 82.34% | 62.95 | 0.66 |
| `sarima_daily` | **17.79** | 27.01 | 5.0497 | 91.62% | 85.00 | 1.91 |
| `lightgbm_native_nan` | 18.46 | 27.14 | 5.1401 | 71.56% | 51.14 | 0.66 |
| `lightgbm_ffill` | 18.38 | **26.80** | 5.1587 | 71.26% | 48.62 | 0.51 |
| `ridge_ffill` | 18.01 | 27.86 | 5.2613 | 87.43% | 70.96 | 1.54 |
| `persistence_24h` | 20.63 | 30.89 | 5.9111 | 93.71% | 113.43 | 0.00 |
| `weekly_seasonal_naive` | 28.40 | 41.76 | 8.1805 | 89.82% | 142.70 | 0.00 |

### Stage 8 Validation Pilot (`outputs/metrics/experiments_pilot_val_phora_durbar.csv`, 80 replays, LightGBM quantiles)
- **By Imputer (mean across policies & 4 outage scenarios):**
  - `none`: Pinball `5.1740`, MAE `18.44`
  - `knn`: Pinball `5.1772`, MAE `18.25`
  - `train_hour_month_median`: Pinball `5.2255`, MAE `18.55` (best under `blocks_24_72h` at `5.2512`)
  - `causal_interp`: Pinball `5.2579`, MAE `18.77`
  - `ffill`: Pinball `5.4017`, MAE `19.24`
- **By Retraining Policy & Calibration (mean across imputers & 4 outage scenarios):**
  - `monthly`: Pinball `5.2152`, `13.0` fits (`7.55s`), Raw Cov `71.15%`, Static CQR `81.20%`, ACI **`89.26%`**
  - `drift_triggered` (`ADWIN`): Pinball `5.2323` (+0.33% vs monthly), **`2.15`** fits (`1.20s`), Raw Cov `70.79%`, Static CQR `81.78%`, ACI **`89.30%`**
  - `error_triggered`: Pinball `5.2700`, `15.5` fits (`8.70s`), Raw Cov `69.25%`, Static CQR `80.00%`, ACI **`89.38%`**
  - `never`: Pinball `5.2715`, `1.0` fit (`0.42s`), Raw Cov `69.84%`, Static CQR `80.61%`, ACI **`89.14%`**

## Known Issues / Limitations
- `error_triggered` with static `1.25 * baseline_mae` threshold over-triggers (15.5 fits/year) during normal seasonal variance shifts; needs seasonal normalization or higher threshold before freezing test config.
- `scripts/audit_mirrors.py` external mirror repos are not present locally, so 2017–2018 AirNow mirror cross-check figures from `PROJECT_BLUEPRINT.md` remain external references.
- Raw CSV licensing (CC BY-SA stated in blueprint) was not live-verified at Open Data Nepal during this offline run.

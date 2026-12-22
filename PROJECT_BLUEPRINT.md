# Project Blueprint

**Drift-Aware PM2.5 Forecasting Under Sensor Outages: Evaluating Imputation and Retraining Strategies in Kathmandu**
*A study using Kathmandu U.S. Diplomatic Post PM2.5 observations*

Version 0.3, 22 December 2026. Status: **Data layer, Stage 1 validation baselines (2019), and Stage 8 validation pilot (80 replays on Phora Durbar) implemented and verified.** The `2020–2021` test split remains frozen and untouched.

## 1. Why this project

This project serves as an end-to-end applied ML and environmental data-engineering study demonstrating:

| Area / Programme Fit | What the project demonstrates |
|---|---|
| Data Engineering (DEAI) | Raw CSV schema/timezone auditing, DuckDB & Parquet storage, reproducible YAML-configured pipelines |
| Systems & MLOps (EDISS) | Drift monitoring (`ADWIN`), retraining policies, automated anti-leakage pytest suite, CI workflow |
| Time-Series & Sensor Analytics (CoDaS) | Irregular/missing sensor gap analysis, controlled outage injection, causal imputation |
| Uncertainty & Experimental Design (EMAI) | Pinball loss, split conformal & Adaptive Conformal Inference (ACI), controlled multi-factor evaluation |
| Sustainability Context (AISS) | Urban air-quality forecasting under realistic low-reliability monitoring infrastructure |

## 2. Data

### 2.1 Sources & Provenance

See [DATASET_CARD.md](DATASET_CARD.md) and [outputs/reports/data_audit.md](outputs/reports/data_audit.md) for full checksums, coverage tables, and licensing caveats.

| Source | Coverage | Licence | Verification Status | Role |
|---|---|---|---|---|
| Open Data Nepal: Air Quality Data in Kathmandu (`phora_durbar`, `embassy`) | `2017-03-03` to `2021-03-13` (local `+05:45`) | Stated CC BY-SA (unverified live; see `DATASET_CARD.md`) | **Both raw CSVs audited and ingested locally (22 Dec 2026)** | Primary (`phora_durbar`) & Replication (`embassy`) |
| AirNow mirror (`hbvj99/EPAAirPollution`) | 2017–2018 | Unverified | Prior Phase 0 script preserved (`scripts/audit_mirrors.py`); external repo not present locally | External audit reference only |
| OpenAQ extract (`Anushil007/PM2.5-Forecasting-using-Tiny-ML`) | 2022–2025 | Unverified | Prior Phase 0 script preserved; external repo not present locally | External audit reference only |

### 2.2 Verified Data Quality (`outputs/reports/data_audit.md`)

- **Grid:** 35,300 continuous hourly slots per station (`2017-03-03 05:00` to `2021-03-13 00:00` `Asia/Kathmandu`).
- **Timestamps & Duplicates:** 0 UTC/local mismatches, 0 off-hour timestamps, 0 duplicate PM2.5 timestamps.
- **Invalid Values:** `phora_durbar` has 2,447 negative rows (2,401 `-999` sentinels); `embassy` has 3,561 negative rows (3,383 `-999` sentinels); 0 NaNs; 0 values ≥ 1,000 µg/m³. Both stations contain occasional isolated daytime `985.0 µg/m³` ceiling spikes alongside genuine winter pollution episodes.
- **Acceptance Gate (≥ 75% calendar coverage in 2018, 2019, 2020):**
  - `phora_durbar`: 78.6% (2018), 91.6% (2019), 91.6% (2020) — **PASSED** (29,385 valid hours; 16.76% grid missingness; longest gap 507 h).
  - `embassy`: 75.8% (2018), 89.1% (2019), 82.6% (2020) — **PASSED** (27,817 valid hours; 21.20% grid missingness; longest gap 506 h).
- **Station Independence:** Distinct physical monitors (`locationId` 3460 vs 3459), Spearman $\rho = 0.9315$, Pearson $r = 0.6225$, mean offset `+8.35 µg/m³` (`phora_durbar - embassy`). Modeled separately (`phora_durbar` primary, `embassy` replication).

### 2.3 Core Decisions

1. **Core window:** March 2017 to March 2021 (captures multiple winter regimes and the 2020 distribution shift where Phora Durbar mean PM2.5 drops from 53.76 µg/m³ in 2019 to 44.10 µg/m³ in 2020 before rising to 101.03 µg/m³ in Jan–Mar 2021).
2. **Primary station:** `phora_durbar`, with `embassy` as independent replication.
3. **Univariate + Calendar Core:** Main models use strictly causal PM2.5 lags, causal rolling statistics, missingness-staleness indicators, and target calendar features (no weather reanalysis, which is unavailable at forecast time).
4. **Preserve Missingness in Processed Storage:** `data/processed/pm25_hourly.parquet` keeps missing PM2.5 values as `NaN` so imputation remains a controlled experimental variable.

## 3. Research Design

### 3.1 Research Questions & Pre-Registered Hypotheses

> **Main Question:** For 24-hour-ahead PM2.5 forecasting in Kathmandu under sensor outages and distribution shift, how do missing-data handling and model retraining policies jointly affect forecast quality, calibration, and computational cost?

- **RQ1:** Which forecasting model is strongest on 2019 validation data?
- **RQ2:** How do causal imputation choices change forecast accuracy as outages become longer and more frequent?
- **RQ3:** Do adaptive triggered retraining policies match monthly retraining at lower computational cost, and does Adaptive Conformal Inference (ACI) stabilize 90% interval coverage?

Pre-registered hypotheses (to be tested on frozen test set once config is finalized):
- **H1:** Differences between imputers grow with outage duration and frequency.
- **H2:** `drift_triggered` retraining stays within 2% of `monthly` retraining on mean pinball loss with fewer fits.
- **H3:** Adaptive Conformal Inference (`ACI`) keeps empirical 90% coverage within 5 percentage points of 90% where static intervals fail.

### 3.2 Chronological Splits (Daily Issue Hour: `08:00` Local Time, 24h Horizon)

| Split | Period (Target Time) | Use |
|---|---|---|
| Train | `2017-03-03` to `2018-12-31` | Initial fitting & pre-calibration tail |
| Validation | `2019-01-01` to `2019-12-31` | Baseline selection, imputer/policy pilot & tuning |
| Test | `2020-01-01` to `2021-03-13` | **Frozen — untouched during development; run once after configuration lock** |

### 3.3 Experimental Factors Implemented (`src/evaluation/replay.py`)

- **Stage 1 Baselines (`src/models/baselines.py`):** `persistence_24h`, `weekly_seasonal_naive`, `sarima_daily`, `ridge_ffill`, `random_forest_ffill`, `lightgbm_native_nan`, `lightgbm_ffill`.
- **Imputers (`src/preprocessing/imputers.py`):** `none` (native LightGBM NaNs), `ffill`, `causal_interp` (causal exponential relaxation toward running causal mean), `train_hour_month_median`, `knn` (`KNNImputer` fitted strictly on training/historical features).
- **Outage Scenarios (`src/preprocessing/outages.py`):** `natural`, `mcar_10pct`, `mcar_30pct`, `blocks_24_72h`, `outage_7d` (hides `pm25_input` and retraining targets only; never masks evaluation truth).
- **Retraining Policies (`src/evaluation/replay.py`):** `never`, `monthly`, `error_triggered`, `drift_triggered` (`river.drift.ADWIN` on 24h-delayed realized errors).
- **Uncertainty Calibration (`src/evaluation/conformal.py`):** Raw LightGBM quantiles vs. Static Split Conformal vs. Online Adaptive Conformal Inference (`ACI`, Gibbs & Candès 2021).

### 3.4 Leakage Guards

- Imputers, scalers, `KNNImputer`, and `ADWIN` see only observations/realized targets with `target_time <= current_issue_time`.
- Enforced by `tests/test_validation_and_experiments.py::test_future_perturbation_invariance_for_imputers_and_features`.

## 4. Technology Stack

- **Runtime:** Python 3.13.3 (`requires-python = ">=3.12"` in `pyproject.toml`; exact versions pinned in `requirements.txt`). Note: updated from the earlier 3.12 note after verifying all 34 packages on Python 3.13.3.
- **Core Libraries:** `pandas`, `numpy`, `pyarrow`, `duckdb`, `scikit-learn`, `lightgbm`, `statsmodels`, `river`, `scipy`, `matplotlib`, `pyyaml`, `pytest`.

## 5. Roadmap

| Phase | Status | Work |
|---|---|---|
| Phase 0: Discovery & Design | Done | Research question, splits, mirror-audit script (`scripts/audit_mirrors.py`) |
| Phase 1: Data Engineering & Audit | **Done (22 Dec 2026)** | Raw CSV audit, `DATASET_CARD.md`, Parquet + DuckDB storage, 4 audit figures |
| Phase 2: Stage 1 Baselines (2019 Val) | **Done (22 Dec 2026)** | 7 baselines evaluated on both stations (validation only) |
| Phase 3: Validation Pilot (RQ2/RQ3) | **Done (22 Dec 2026)** | 80-replay pilot (`phora_durbar`, 2019 Val) + Pareto/outage/calibration plots |
| Phase 4: Multi-Seed Validation & Embassy Replication | Next | Run `scripts/run_experiments.py --mode full_val` on both stations; tune `error_triggered` threshold |
| Phase 5: Frozen Test Evaluation (2020–2021) | Pending | Lock config, run single frozen test evaluation, compute weekly block bootstrap CIs |
| Phase 6: Write-up & Optional Dashboard | Pending | Full literature verification, Streamlit dashboard (optional), final research report |

## 6. Risks & Integrity Notes

- **Unverified external references:** Citations listed in earlier planning drafts (Gama et al. 2014, Bifet & Gavaldà 2007, Gibbs & Candès 2021, Du et al. 2023) should be read in full before formal academic citation.
- **Research-only scope:** Forecasts are strictly for offline methodological evaluation, not operational health advisories.

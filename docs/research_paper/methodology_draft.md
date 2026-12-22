# Methodology Draft

**Status:** Draft based on implemented code/config and executed validation-stage artifacts. No test-set evaluation is reported.

## 1. Study Design Overview

This study evaluates 24-hour-ahead PM2.5 forecasting under sensor outages and temporal drift using a chronological, leakage-controlled rolling-origin framework. The design combines:

- causal time-series feature construction,
- baseline model comparison (Stage 1),
- controlled outage injection,
- causal imputation strategies,
- retraining policies (scheduled/adaptive),
- and uncertainty calibration (raw quantiles, static split conformal, ACI).

The primary station is Phora Durbar; Embassy is used as an independent replication station. All model-selection decisions are intended to be made on validation data only.

## 2. Data and Preprocessing

### 2.1 Data sources and storage

- Raw inputs: two Open Data Nepal / U.S. Diplomatic Post CSV files in `data/raw/` (Phora Durbar and Embassy).
- Audit/ingestion scripts: `scripts/run_audit.py`, `scripts/run_ingest.py`.
- Processed outputs: `data/interim/all_parameters_standardized.parquet`, `data/processed/pm25_hourly.parquet`, `data/processed/kathmandu_aq.duckdb`.
- Data documentation: `DATASET_CARD.md`, `outputs/reports/data_audit.md`, `outputs/reports/data_audit.json`.

### 2.2 Time handling and quality rules

- Local timezone: `Asia/Kathmandu` (UTC+05:45), as configured in `configs/project.yaml`.
- Hourly grid constructed from 2017-03-03 05:00 to 2021-03-13 00:00 local (per dataset card/audit).
- PM2.5 validity rule: `0 <= pm25 < 1000`; negative/sentinel values treated as invalid (`-999` observed). Missing values are preserved as `NaN` in processed storage.
- The project explicitly retains isolated `985.0` spikes as valid per the configured rule (documented limitation/risk).

### 2.3 Chronological splits (no random split)

Configured in `configs/project.yaml`:

- Train: 2017-03-01T00:00:00+05:45 to 2018-12-31T23:00:00+05:45
- Validation: 2019-01-01T00:00:00+05:45 to 2019-12-31T23:00:00+05:45
- Test: 2020-01-01T00:00:00+05:45 to 2021-03-31T23:00:00+05:45 (config value; **date discrepancy noted** because actual observed data end at 2021-03-13 00:00:00+05:45)

The test split is designated frozen and must not be used for tuning or model selection.

## 3. Forecasting Task and Feature Engineering

### 3.1 Task definition

- Forecast target: PM2.5 concentration at `t + 24h`.
- Issue time: daily 08:00 local time (`issue_hour_local=8`).
- Rolling-origin evaluation produces one-day-ahead (24h horizon) forecasts at each eligible issue time.

### 3.2 Causal supervised dataset

Implemented in `src/features/engineering.py` (`build_causal_features`):

- Input series is a single-station hourly continuous grid.
- Target (`y_true`) is the un-imputed observed PM2.5 shifted by `-24h`.
- Feature rows are built only where target timestamp exists; optional filtering to issue hour.
- A hard check enforces contiguous 1-hour spacing.

### 3.3 Predictor features (causal)

- Current observed/input value at issue time (`pm25_t0`) and observation indicator (`is_observed_t0`).
- Lag features: configured lags `[1,2,3,6,12,24,48,72,168]` plus `144` in baseline/replay code paths.
- Rolling statistics over windows `[6,24,72,168]`: mean, std (NaN std filled to 0), valid-observation fraction.
- Missingness/staleness: `hours_since_last_valid` (causal).
- Short-term difference: `diff_24h`.
- Target calendar features known at issue time: hour/day-of-week/month and sin/cos encodings (hour-of-day, day-of-year).

No future covariates are used in the core pipeline.

## 4. Baseline Models (Stage 1, RQ1)

Implemented in `src/models/baselines.py` and executed by `scripts/run_baselines.py` (validation 2019 only).

- `persistence_24h`: `pm25(t)` with train-median fallback.
- `weekly_seasonal_naive`: lag-144h value (same hour one week before target), with fallback logic.
- `sarima_daily`: SARIMA(1,0,1)(1,0,1,7) on daily issue-hour series with causal rolling 1-step forecasts.
- `ridge_ffill`: median-imputed + standardized Ridge regression on causal features.
- `random_forest_ffill`: Random Forest with median imputation; interval approximated from tree ensemble spread.
- `lightgbm_native_nan`: LightGBM quantile models (0.05/0.50/0.95) using native NaN handling.
- `lightgbm_ffill`: LightGBM quantile models on causally forward-filled features.

Quantile predictions are post-processed to enforce non-crossing and non-negative bounds.

## 5. Controlled Outage Injection (RQ2)

Implemented in `src/preprocessing/outages.py`.

### 5.1 Scenarios (configured)

- `natural` (no injected mask)
- `mcar_10pct` (random point missingness, 10%)
- `mcar_30pct` (random point missingness, 30%)
- `blocks_24_72h` (repeated contiguous blocks, 24–72h, target missing rate 15%)
- `outage_7d` (single 168-hour block)

### 5.2 Masking rules

- Outages are applied only to selected splits (validation by default in replay experiments).
- Ground-truth `pm25` is preserved.
- Masked input stream is stored as `pm25_input`; observation flags and `hours_since_last_valid` are recomputed causally from masked inputs.
- This prevents hidden ground-truth availability from leaking into features.

## 6. Causal Imputation Strategies (RQ2)

Implemented in `src/preprocessing/imputers.py` and used in `src/evaluation/replay.py`.

- `none`: leave NaNs (LightGBM native handling).
- `ffill`: causal forward fill.
- `causal_interp`: causal gap handling (no future endpoint use); trailing/open gaps handled causally (damped relaxation toward causal running mean / forward behavior as implemented).
- `train_hour_month_median`: fill using medians learned from training-mask rows grouped by (month, hour), with global train median fallback.
- `knn`: feature-level KNN imputation (`KNNImputer`, distance-weighted, k=5) fit on training feature matrix only, then applied to evaluation features.

All imputer/statistics fitting is restricted to pre-evaluation (training/initial) data according to replay design.

## 7. Rolling-Origin Replay and Retraining Policies (RQ3)

Implemented in `src/evaluation/replay.py` and orchestrated by `scripts/run_experiments.py` / `scripts/tune_error_policy.py`.

### 7.1 Replay protocol

- Build supervised rows from causally imputed/masked input series.
- Initial training set: train split for validation replay (`init_splits=('train',)` when evaluating validation).
- Fit initial LightGBM quantile bundle (q=0.05, 0.50, 0.95).
- For each issue time in evaluation split:
  1. reveal matured predictions whose `target_time <= current_issue_time` (24h delay respected),
  2. update error/drift/conformal state using realized observations only,
  3. check retraining trigger (cooldown respected),
  4. refit model on eligible observed history (`target_time <= current_issue_time`, non-missing observed target),
  5. issue new forecast and store interval predictions.

### 7.2 Retraining policies

- `never`: single initial fit.
- `monthly`: refit on month change.
- `error_triggered`: legacy rolling-MAE trigger against pre-eval tail MAE (ratio parameter; tuning explored 1.25).
- `error_triggered_oof`: rolling MAE trigger normalized by global blocked out-of-fold MAE (validation-only OOF inside init_train).
- `error_triggered_seasonal`: rolling normalized error trigger using seasonal OOF MAE baselines (Nepal seasons).
- `drift_triggered`: ADWIN-based drift detection on realized absolute errors (`delta=0.002`, cooldown 14 days).

The main experiment runner currently exposes the four base policy names; tuned error-policy variants are evaluated via `scripts/tune_error_policy.py`.

## 8. Uncertainty Calibration

Implemented in `src/evaluation/conformal.py`.

- **Raw intervals:** LightGBM quantile predictions (q05, q95), with quantile-order enforcement.
- **Static split conformal:** residual scores from pre-evaluation calibration tail; conservative finite-sample quantile adjustment.
- **Adaptive Conformal Inference (ACI):** online alpha adaptation (`gamma=0.05`, target alpha 0.10) using rolling calibration scores and delayed realized outcomes.

Coverage/width are evaluated for raw, static CQR, and ACI intervals overall and by season.

## 9. Metrics and Evaluation

Implemented in `src/evaluation/metrics.py`.

- Point/probabilistic accuracy: MAE, RMSE, pinball losses (0.05/0.50/0.95), mean pinball loss.
- Interval quality: empirical 90% coverage and mean interval width.
- Seasonal stratification: Winter (DJF), Pre-Monsoon (MAM), Monsoon (JJAS), Post-Monsoon (ON).
- Robustness: outage-subset metrics (`outage_mae`, `outage_pinball`) where `is_observed_t0 == 0`.
- Efficiency: `n_fits`, `fit_seconds`, `predict_seconds`.
- Statistical comparison utility: paired weekly block bootstrap for mean loss differences (`weekly_block_bootstrap_diff`) — implemented but not yet used in a frozen test report.

## 10. Leakage Prevention and Validation Controls

Implemented in `src/evaluation/validation.py` and tested in `tests/`.

- Chronological checks: monotonic unique timestamps, regular 1-hour grid, split order train < val < test.
- Supervised leakage checks: `target_time == issue_time + horizon`, monotonic issue times, no train targets beyond train end.
- Future-perturbation invariance test: mutating values strictly after a cutoff does not change past imputed features.
- Outage integrity tests: injected outages do not alter `pm25` truth and do not inject into train split when configured for val/test.
- Rolling replay causality: only matured outcomes (`target_time <= current_issue_time`) update errors/conformal state; retraining uses observed targets available by issue time.

## 11. Current Execution Status (Methodology-Relevant)

- Completed and verified on validation: data audit, ingestion, Stage 1 baselines (both stations), Stage 8 pilot (Phora Durbar), Phase 2 policy tuning (both stations), and 12 automated tests.
- Not yet executed: multi-seed full validation matrix and single frozen test evaluation (2020–2021).
- Any results cited in drafts must be labeled preliminary validation results unless produced by a locked test run.

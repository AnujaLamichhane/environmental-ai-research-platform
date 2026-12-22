# Paper Outline (Initial Draft)

**Working title:** Drift-Aware PM2.5 Forecasting Under Sensor Outages: Evaluating Imputation and Retraining Strategies in Kathmandu

**Document status:** Planning/drafting outline prepared on 2026-12-22. This is not a publication-ready manuscript. All reported empirical results are **preliminary validation-split results (2019)** unless explicitly labeled otherwise; the 2020–2021 test split remains frozen and unused for model selection.

## 1. Proposed Contribution and Scope

- **Core problem:** 24-hour-ahead PM2.5 forecasting for Kathmandu using U.S. Diplomatic Post monitor data under realistic missingness (natural gaps and injected sensor outages) and temporal distribution shift.
- **Main contribution (proposed):** A leakage-controlled evaluation framework that jointly compares causal missing-data handling, retraining policies (scheduled/error-triggered/drift-triggered), and uncertainty calibration (raw quantiles, split conformal, Adaptive Conformal Inference) under a chronological rolling-origin protocol.
- **Scope boundary:** Offline historical benchmark/research study. Not an operational public-health advisory system.

## 2. Target Venue/Format Assumptions (to be confirmed)

- **To verify:** target venue (environmental informatics / applied ML / time-series workshop or journal), length limit, and formatting style.
- **Implication for drafting:** keep methods reproducible and emphasize experimental validity (chronological splits, leakage guards, frozen test protocol).

## 3. Section-by-Section Outline

### Abstract (draft after test evaluation is frozen/run)
- Context: low-reliability urban air-quality sensing and distribution shift.
- Gap: imputation, retraining, and interval calibration are often evaluated separately; leakage controls are not always explicit.
- Methods: causal feature pipeline, controlled outage injection, rolling-origin replay, ACI/CQR-style calibration, retraining policies.
- Results: **placeholder** (validation-only preliminary evidence currently available; final test results pending frozen evaluation).
- Conclusion: practical trade-off among accuracy, calibration, robustness, and compute.

### 1. Introduction
- Motivation: Kathmandu PM2.5 forecasting under sensor outages and non-stationarity.
- Why this is difficult: missing observations, long gaps, regime shifts (including 2020 change), and delayed label realization for 24 h forecasts.
- Research question and sub-questions (RQ1–RQ3; see `research_objectives.md`).
- Summary of planned contributions and evaluation protocol.
- Explicit statement of what is preliminary vs. pending.

### 2. Related Work (plan; verification required)
- PM2.5/air-quality forecasting (especially low-resource/urban monitoring contexts).
- Missing-data handling for time-series sensor streams (causal vs. non-causal imputation).
- Concept drift/adaptive learning and retraining policies.
- Conformal prediction / adaptive conformal inference for time series.
- Positioning: joint, leakage-controlled evaluation under controlled outages.

### 3. Data and Problem Setup
- Data source: Open Data Nepal / U.S. Diplomatic Post Kathmandu PM2.5 (Phora Durbar primary, Embassy replication). Use `DATASET_CARD.md` for verified facts.
- Coverage, missingness, sentinels (`-999`), and quality issues (isolated `985.0` spikes retained per validity rule).
- Chronological splits: train 2017-03-03 to 2018-12-31, validation 2019-01-01 to 2019-12-31, test 2020-01-01 to 2021-03-13 (data end) / config end value requires reconciliation (see unresolved questions).
- Forecast task: daily issue at 08:00 local (`Asia/Kathmandu`, UTC+05:45), horizon 24 h.

### 4. Methodology
- Causal feature engineering (lags, rolling stats, calendar, missingness/staleness indicators).
- Baseline models (Stage 1): persistence, weekly seasonal naive, SARIMA daily, Ridge/RF/LightGBM variants.
- Causal imputers: `none`, `ffill`, `causal_interp`, `train_hour_month_median`, `knn` (train-fitted only).
- Controlled outage scenarios: natural, MCAR 10/30%, repeated 24–72 h blocks, single 7-day outage; mask inputs only, preserve truth.
- Retraining policies: never, monthly, error-triggered (legacy/O O F/seasonal-normalized variants under tuning), drift-triggered (ADWIN).
- Uncertainty: raw LightGBM quantiles, static split conformal (CQR-style residual scores), ACI with delayed updates.
- Leakage-prevention and validation checks.

### 5. Experimental Protocol
- Stage 1 baseline selection on 2019 validation.
- Stage 8 pilot replay matrix (validation only).
- Phase 2 policy tuning (validation only).
- Planned multi-seed full validation (not yet run) and frozen test evaluation (not yet run).
- Metrics: MAE, RMSE, pinball loss (mean of configured quantiles), 90% interval coverage/width (raw/static/ACI), outage-subset metrics, n_fits, fit/predict seconds.
- Statistical comparison plan: paired weekly block bootstrap for test-period differences (utility implemented; not yet executed on test).

### 6. Preliminary Results (Validation Only)
- Baseline validation results (Phora Durbar + Embassy) — **preliminary**.
- Pilot imputation/policy/outage results (Phora Durbar, seed 42) — **preliminary**.
- Policy-tuning results (both stations, natural + blocks_24_72h, seed 42) — **preliminary**.
- Observed trade-offs (accuracy/calibration/cost) with caution about limited seeds/scenarios.

### 7. Discussion
- Interpretation of imputation robustness under outage types.
- Retraining cost vs. accuracy/calibration trade-off.
- Why ACI may improve empirical coverage under shift (validation evidence only).
- Operational/reproducibility implications for sensor-sparse settings.

### 8. Threats to Validity / Limitations
- Single-city, two-station dataset; limited period (2017–2021).
- 2017 missingness and possible feed-aggregation gaps.
- 2020 regime shift (COVID-19 context) is both a challenge and a study feature.
- Validation-only tuning currently; no final test results yet.
- External mirror audit not locally reproduced; license live-verification pending.
- Hyperparameter search limited; some implementation comparability caveats (documented).

### 9. Conclusion and Future Work
- Summarize validated framework and preliminary evidence.
- Pending: multi-seed validation, frozen test evaluation, replication reporting, full citation verification.
- Future: additional stations/cities, richer exogenous features (with leakage controls), probabilistic models, deployment-oriented monitoring.

## 4. Figures/Tables to Prepare (from existing artifacts)

- Table: dataset summary / split coverage (from `DATASET_CARD.md`, audit report).
- Table: Stage 1 baseline metrics (validation 2019, both stations).
- Table: pilot/tuning policy comparison (validation only; clearly labeled).
- Figure: audit coverage/gap/seasonality/time series (`outputs/figures/audit_*.png`).
- Figure: imputation vs. outage and retraining Pareto (`outputs/figures/*pilot_phora_durbar.png`).
- Figure/table to generate later (after frozen test): test comparison with uncertainty intervals.

## 5. Writing Dependencies / Gates

- Must not report final test performance until configuration is frozen and test is run once.
- Must verify all citations before submission.
- Must reconcile config/README test-end date (`2021-03-31` in config vs `2021-03-13` actual data end).
- Must document AI-assistance and reproducibility per repository policy/venue rules.

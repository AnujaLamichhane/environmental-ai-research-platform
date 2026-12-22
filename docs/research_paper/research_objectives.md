# Research Objectives and Questions (Draft)

**Project:** Drift-Aware PM2.5 Forecasting Under Sensor Outages: Evaluating Imputation and Retraining Strategies in Kathmandu  
**Status:** Drafted from `PROJECT_BLUEPRINT.md`, `PROJECT_PROGRESS.md`, `configs/project.yaml`, and implemented code. Validation-only preliminary evidence exists; test-set evaluation is pending.

## 1. Overall Research Aim

To evaluate, under a leakage-controlled chronological protocol, how causal missing-data handling and model retraining policies jointly affect 24-hour-ahead PM2.5 forecasting performance, uncertainty calibration, outage robustness, and computational cost in Kathmandu.

## 2. Primary Research Question

**RQ (main):** For 24-hour-ahead PM2.5 forecasting in Kathmandu under sensor outages and distribution shift, how do missing-data handling and model retraining policies jointly affect forecast quality, calibration, and computational cost?

## 3. Sub-Questions

### RQ1 — Baseline model selection (validation)
Which forecasting model provides the strongest validation performance for 24-hour-ahead PM2.5 prediction under natural missingness?

- **Operationalization (implemented):** Compare persistence, weekly seasonal naive, SARIMA daily, Ridge (ffill), Random Forest (ffill), LightGBM native-NaN, and LightGBM ffill on 2019 validation for both stations.
- **Primary metric:** mean pinball loss (0.05/0.50/0.95). Secondary: MAE, RMSE, 90% interval coverage/width, runtime.
- **Current status:** Completed on validation (2019) for Phora Durbar and Embassy. **Preliminary validation evidence** only.

### RQ2 — Missingness and causal imputation robustness
How do causal imputation strategies affect forecast accuracy and uncertainty when outages become longer and more frequent?

- **Operationalization (implemented):** Compare `none`, `ffill`, `causal_interp`, `train_hour_month_median`, and `knn` under controlled outage scenarios (`natural`, `mcar_10pct`, `mcar_30pct`, `blocks_24_72h`, `outage_7d`) in rolling-origin replay.
- **Primary metrics:** mean pinball loss, MAE/RMSE; outage-subset MAE/pinball; interval metrics.
- **Current status:** Pilot validation matrix completed on Phora Durbar (seed 42; excludes `mcar_30pct` in pilot mode). Additional tuning used a reduced imputer/scenario subset. Multi-seed/full validation pending.

### RQ3 — Retraining and calibration under drift
Do adaptive retraining policies match scheduled retraining at lower computational cost, and does Adaptive Conformal Inference (ACI) stabilize 90% interval coverage under distribution shift?

- **Operationalization (implemented):** Compare `never`, `monthly`, `error_triggered` (legacy and tuned variants), and `drift_triggered` (ADWIN). Compare raw quantile intervals, static split conformal, and ACI.
- **Primary metrics:** mean pinball loss, 90% coverage (overall/seasonal), interval width, n_fits, fit_seconds.
- **Current status:** Pilot and policy-tuning runs completed on validation only. Final policy selection and test confirmation pending.

## 4. Pre-Registered-Style Hypotheses (from blueprint; to test on frozen test set)

The following hypotheses are stated in `PROJECT_BLUEPRINT.md` and should be treated as **pre-registered intentions pending formal freezing before test evaluation**:

- **H1:** Differences between imputers grow with outage duration and frequency.
- **H2:** `drift_triggered` retraining stays within 2% of `monthly` retraining on mean pinball loss with fewer fits.
- **H3:** Adaptive Conformal Inference (`ACI`) keeps empirical 90% coverage within 5 percentage points of 90% where static intervals fail.

**Important:** These hypotheses must not be declared supported/unsupported until the frozen 2020–2021 test evaluation is run under a locked configuration.

## 5. Specific Objectives

1. **Data integrity objective:** Audit raw CSVs, document provenance/quality limitations, and build reproducible processed datasets (Parquet/DuckDB) without imputing away missingness in stored processed data.
2. **Methodological validity objective:** Enforce chronological splitting and causal feature/imputation/retraining/conformal updates with no future leakage.
3. **Modeling objective:** Establish strong but simple baselines and a quantile LightGBM replay model for controlled experiments.
4. **Robustness objective:** Quantify performance degradation under controlled outage masks while preserving ground-truth evaluation labels.
5. **Adaptation objective:** Measure accuracy-cost-calibration trade-offs across retraining policies.
6. **Uncertainty objective:** Compare raw, static conformal, and ACI interval behavior overall and by season.
7. **Reproducibility objective:** Provide config-driven scripts, tests, and documented artifacts for validation-stage results.

## 6. Preliminary Validation Observations (not final findings)

The items below are **preliminary validation-only observations** to guide protocol finalization; they are not test results and not final conclusions.

- Stage 1 (Phora Durbar validation, n=334): Random Forest ffill had the lowest mean pinball loss (4.9585) among baselines; SARIMA daily had the lowest MAE (17.79) and high raw 90% coverage (91.62%). LightGBM variants were competitive on MAE/RMSE but under-covered at raw 90%.
- Stage 1 (Embassy validation, n=328): Random Forest ffill and LightGBM variants were top by pinball; weekly seasonal naive and persistence were weak.
- Stage 8 pilot (Phora Durbar, 80 replays, 4 scenarios, 5 imputers, 4 policies, seed 42): mean pinball by imputer ranged narrowly (`none` 5.1740 to `ffill` 5.4017); `monthly` and `drift_triggered` had similar mean pinball (5.2152 vs 5.2323) with different fit counts (13.0 vs 2.15). Mean ACI coverage was ~89.1–89.4% across policies versus ~69–71% raw and ~80–82% static CQR.
- Phase 2 policy tuning (both stations, natural + blocks_24_72h, 2 imputers, seed 42): error-triggered variants showed sensitivity to threshold/normalization; some seasonal-normalized settings reduced fit frequency relative to legacy error triggering while maintaining similar validation pinball. This motivates a pre-registered multi-seed validation selection protocol.

## 7. Out of Scope (current project)

- Real-time deployment or health-advisory issuance.
- Causal claims about health impacts.
- Multivariate forecasting with meteorological/traffic inputs (not included in current core pipeline).
- Claims of generalization beyond the studied stations/time window without further validation.

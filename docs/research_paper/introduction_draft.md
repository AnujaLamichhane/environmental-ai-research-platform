# Introduction (Draft)

**Paper working title:** Drift-Aware PM2.5 Forecasting Under Sensor Outages: Evaluating Imputation and Retraining Strategies in Kathmandu  
**Draft status:** Initial narrative draft. Empirical statements are limited to preliminary validation (2019) results already produced by the project; no final test-set claims are made.

## 1. Motivation

Fine particulate matter (PM2.5) is a major urban air-quality concern, and short-horizon forecasts can support planning and risk awareness. In practice, forecasting systems for cities with constrained monitoring infrastructure must operate with imperfect data: sensors go offline, data streams contain missing values and sentinels, and the statistical properties of pollution time series can shift over time. Kathmandu is a relevant case because the available monitoring record includes both substantial missingness and visible temporal regime changes.

This project studies 24-hour-ahead PM2.5 forecasting using hourly observations from two U.S. Diplomatic Post stations in Kathmandu (Phora Durbar and Embassy), as documented in the project's dataset card. The focus is not only predictive accuracy but also the reliability of the forecasting workflow under outages and distribution shift. In particular, the project examines how causal missing-data handling, retraining policy choice, and uncertainty calibration interact.

## 2. Practical and Methodological Problem

The forecasting setting considered here has three coupled challenges.

First, **sensor outages and irregular missingness** affect both model inputs and the data available for model updates. Missingness can occur as isolated gaps or as longer contiguous blocks. If imputation uses future information, evaluation can become optimistic; therefore, missing-data handling must be causal.

Second, **distribution shift** can degrade a model trained on earlier periods. The audited data show a shift in PM2.5 levels around 2020 (mean PM2.5 at Phora Durbar declines from 53.76 µg/m³ in 2019 to 44.10 µg/m³ in 2020, then rises to 101.03 µg/m³ in Jan–Mar 2021; source: `DATASET_CARD.md` / audit outputs). This motivates evaluation of scheduled and adaptive retraining policies.

Third, **uncertainty estimates can be miscalibrated** when data are missing or shifted. For decision support, interval coverage matters alongside point accuracy. The project therefore compares raw quantile intervals, split conformal intervals, and Adaptive Conformal Inference (ACI) in a rolling-origin setting with delayed target realization.

## 3. Gap Addressed by This Project

Many forecasting studies report accuracy for a fixed cleaned dataset. Fewer studies evaluate, within one leakage-controlled protocol, the joint effect of (i) causal imputation under controlled outage patterns, (ii) retraining triggers under delayed labels, and (iii) online conformal calibration. This project addresses that gap by implementing a reproducible benchmark pipeline for Kathmandu PM2.5 with explicit chronological splits, anti-leakage checks, and controlled outage injection that masks inputs but preserves ground truth for evaluation.

The project is intentionally scoped as an offline historical benchmark. The repository and configuration also record data-quality caveats (e.g., `-999` sentinels, isolated `985.0` spikes, unverified live license metadata, and unavailable external mirror repositories for local cross-check reproduction).

## 4. Research Question and Objectives

The main research question is:

> For 24-hour-ahead PM2.5 forecasting in Kathmandu under sensor outages and distribution shift, how do missing-data handling and model retraining policies jointly affect forecast quality, calibration, and computational cost?

The study operationalizes this question through three sub-questions: baseline model selection on 2019 validation (RQ1), robustness of causal imputers under increasing outage severity (RQ2), and the accuracy-cost-calibration trade-off of retraining policies with conformal uncertainty (RQ3). Detailed objectives and hypotheses are provided in `research_objectives.md`.

## 5. Evaluation Design (Summary)

The pipeline uses a strict chronological design. The configured splits are train (2017-03-03 to 2018-12-31), validation (2019-01-01 to 2019-12-31), and test (2020-01-01 to 2021-03-13 actual data end; configuration date reconciliation pending). Forecasts are issued at 08:00 local time for a 24-hour horizon. Features are constructed causally from lagged PM2.5 values, rolling statistics, missingness/staleness indicators, and calendar variables.

The experimental framework compares five causal imputation strategies, five outage scenarios (including natural gaps), four base retraining policies plus tuned error-trigger variants for validation analysis, and three interval modes (raw, static conformal, ACI). Leakage controls include future-perturbation invariance tests, chronological split checks, and masking of only input/retraining observations during injected outages.

## 6. Preliminary Evidence (Validation Only)

Preliminary validation results (2019) indicate that the problem is non-trivial and that trade-offs are present. On Phora Durbar validation (n=334 valid target rows), Random Forest with forward-fill achieved the lowest mean pinball loss among Stage 1 baselines (4.9585), while SARIMA daily achieved the lowest MAE (17.79) and strong raw 90% coverage (91.62%). LightGBM quantile models were competitive on point accuracy but showed under-coverage in raw intervals.

In the Stage 8 pilot replay (Phora Durbar, 80 runs, seed 42, validation only), average ACI coverage was close to the 90% target across policies (~89.1–89.4%), whereas raw and static conformal coverage were lower on average. Monthly and drift-triggered retraining had similar mean pinball loss (5.2152 vs. 5.2323) but different average fit counts (13.0 vs. 2.15). These observations are preliminary and were used to motivate a policy-tuning and multi-seed validation protocol; they do not constitute final test-set evidence.

## 7. Contribution and Paper Organization

The intended contributions of the full paper are: (1) a reproducible, leakage-aware PM2.5 forecasting benchmark for Kathmandu under outages; (2) a joint evaluation of causal imputation, retraining, and conformal calibration; and (3) an empirical analysis of accuracy-calibration-cost trade-offs under distribution shift. The remainder of the paper will describe data and validation design, methodology, experimental protocol, preliminary validation findings, and planned frozen-test evaluation.

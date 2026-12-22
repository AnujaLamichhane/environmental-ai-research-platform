# Literature Review Plan (Draft)

**Purpose:** Define a focused, verifiable literature review plan for the paper. This document does **not** invent citations or claim that specific papers have been read. Candidate works mentioned in project notes are listed only as items to verify.

## 1. Review Goals

The literature review should support four claims/tasks:

1. Motivate PM2.5 short-horizon forecasting in urban, data-scarce, or sensor-imperfect settings (with Kathmandu/South Asia context where verifiable).
2. Position the project relative to prior work on missing-data handling in time-series forecasting, especially causal handling under outages.
3. Position the retraining/drift-adaptation component relative to concept-drift monitoring and adaptive model maintenance.
4. Position uncertainty calibration relative to conformal prediction for regression/time series and adaptive conformal methods under distribution shift.

## 2. Scope and Inclusion Criteria

### Inclusion criteria (to apply during screening)
- Peer-reviewed papers, reputable preprints, or official methodological references relevant to the four goals above.
- Studies/method papers with clear problem definition (forecast horizon, data type, leakage controls or evaluation setup).
- For PM2.5 applications: urban air-quality forecasting studies with explicit temporal validation; preference for studies addressing missing data or non-stationarity.
- For methods: original or canonical sources for ADWIN, conformalized quantile regression, and adaptive conformal inference, plus recent time-series applications.

### Exclusion criteria
- Studies without temporal validation when claiming forecasting performance.
- Methods requiring future information for imputation unless explicitly framed as oracle/offline analysis.
- Non-verifiable blog posts or uncited summaries as primary evidence.

## 3. Thematic Structure (Planned)

### Theme A — PM2.5 forecasting in urban / South Asian contexts
- **Question to answer:** What forecasting horizons, model classes, and validation practices are common for PM2.5 prediction, especially in Kathmandu/South Asia?
- **What to extract:** dataset period, station count, horizon, features, missing-data treatment, split strategy, metrics, uncertainty reporting.
- **Project link:** justify 24h horizon, daily 08:00 issue time, baseline choices, and validation-only model selection.

### Theme B — Missing data and sensor outages in environmental time series
- **Question to answer:** How are missing values/outages handled in air-quality forecasting pipelines, and which methods risk leakage?
- **What to extract:** imputation method class (forward fill, interpolation, model-based, kNN, deep learning), causality assumptions, outage simulation design, evaluation under missingness.
- **Project link:** motivate causal imputers (`ffill`, causal interpolation, train-only medians, train-fitted kNN) and controlled outage masks that preserve ground truth.

### Theme C — Distribution shift, concept drift, and retraining policies
- **Question to answer:** When do scheduled vs. triggered retraining strategies help under temporal drift, and how are triggers defined?
- **What to extract:** drift signal (error-based, data-based), trigger thresholds, cooldowns, computational cost reporting, delayed-label handling.
- **Project link:** motivate `never/monthly/error_triggered/drift_triggered` comparisons and ADWIN-based trigger; report fit counts/runtime.

### Theme D — Probabilistic forecasting and conformal calibration
- **Question to answer:** How are prediction intervals calibrated for time series, and how does adaptive conformal inference handle shift?
- **What to extract:** interval construction (quantile, conformal), calibration split design, coverage/width trade-offs, online update rules, assumptions/limitations.
- **Project link:** motivate raw quantiles + split conformal + ACI comparison and seasonal coverage analysis.

### Theme E — Evaluation methodology and leakage prevention (cross-cutting)
- **Question to answer:** What are recommended practices for temporal validation and leakage avoidance in forecasting?
- **What to extract:** rolling-origin evaluation, blocked bootstrap/significance for time series, leakage pitfalls, reproducibility practices.
- **Project link:** support chronological splits, future-perturbation tests, delayed outcome revelation, and weekly block bootstrap plan.

## 4. Candidate Method References to Verify (from project blueprint; not yet verified)

The blueprint names the following as candidate methodological references. **Full bibliographic details and claims must be verified before citation**:

- Gama et al. (2004/2014 citation in blueprint needs verification) — concept drift / adaptive learning context (verify exact work and year).
- Bifet & Gavaldà (2007) — ADWIN (verify exact title, venue, year).
- Gibbs & Candès (2021) — Adaptive Conformal Inference (verify exact title, venue, year).
- Romano et al. (2019) — conformalized quantile regression (mentioned in code docstring; verify).
- Du et al. (2023) — referenced in blueprint notes; relevance/claims must be verified.

**Action:** replace this candidate list with verified BibTeX entries only after reading primary sources.

## 5. Search Strategy (to execute later)

### Databases/sources
- Google Scholar, Semantic Scholar, Scopus/Web of Science (if access available), arXiv (for preprints; verify peer-reviewed status).

### Keyword combinations (examples)
- "PM2.5 forecasting Kathmandu Nepal hourly"
- "air quality sensor outages missing data forecasting"
- "time series imputation causal forecasting leakage"
- "rolling origin forecast retraining concept drift"
- "ADWIN drift detection time series forecasting"
- "conformal prediction time series prediction intervals"
- "adaptive conformal inference distribution shift"
- "quantile regression PM2.5 uncertainty calibration"

### Screening workflow
1. Collect candidate records and de-duplicate.
2. Screen titles/abstracts for relevance to Themes A–E.
3. Full-text read for methods/evaluation details.
4. Extract evidence into a matrix (citation, domain, data, horizon, split, leakage controls, missingness handling, drift/calibration method, metrics, limitations).
5. Mark each citation as "verified/read" before use in manuscript.

## 6. Evidence Extraction Matrix (to be filled)

| Theme | Citation (verified) | Study type | Data/context | Forecast horizon | Missingness/outage handling | Drift/retraining | Uncertainty/calibration | Validation protocol | Key finding | Limitation / relevance to our paper |
|---|---|---|---|---|---|---|---|---|---|---|
| A | TBD |  |  |  |  |  |  |  |  |  |
| B | TBD |  |  |  |  |  |  |  |  |  |
| C | TBD |  |  |  |  |  |  |  |  |  |
| D | TBD |  |  |  |  |  |  |  |  |  |
| E | TBD |  |  |  |  |  |  |  |  |  |

## 7. Known Gaps / Risks to Address in Review

- Avoid overclaiming novelty before mapping existing joint imputation+retraining+conformal studies.
- Distinguish methodological references (ADWIN/ACI/CQR) from domain-specific PM2.5 applications.
- Verify whether Kathmandu-specific PM2.5 forecasting baselines are comparable (same stations/horizons/metrics).
- Ensure all cited claims about COVID-19/2020 regime shift are supported by data or cited sources, not speculation.
- Confirm licensing/provenance statements for Open Data Nepal/AirNow/US Embassy data from primary sources.

## 8. Deliverable for Next Writing Step

- A verified bibliography (`.bib` or reference list) with 15–35 core references.
- A 1–2 page synthesized Related Work draft organized by Themes A–E.
- A positioning paragraph explicitly stating what is and is not novel relative to verified prior work.

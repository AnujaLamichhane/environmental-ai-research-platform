# Unresolved Research Questions and Open Items

**Status:** Drafted on 2026-12-22 after inspection of code, configs, metrics, and documentation. This document lists decisions/questions that must be resolved before frozen test evaluation or paper submission.

## 1. Protocol / Decision Questions (Blocking for Final Evaluation)

1. **Frozen configuration not yet selected.** Which (model, imputer, policy variant, hyperparameters, conformal setting) will be locked for the single 2020–2021 test evaluation? Current evidence is validation-only and mixed across metrics.
2. **Multi-seed validation not run.** The pilot and tuning runs use seed 42 only. How stable are rankings across configured seeds `[42, 1337, 2026]` and across both stations?
3. **Policy-candidate scope for full validation.** Will full validation include only base policies (`never/monthly/error_triggered/drift_triggered`) as currently supported by `scripts/run_experiments.py`, or also tuned seasonal/O O F error-trigger variants from `scripts/tune_error_policy.py`? The runner currently cannot pass `policy_params`/`policy_variant`.
4. **Selection rule not pre-registered in executable form.** What is the exact primary metric and tie-breaking rule (pinball vs MAE, ACI coverage constraint, outage robustness, cost)? A defensible rule must be fixed before seeing test results.
5. **Station-specific vs unified configuration.** If Phora Durbar and Embassy favor different configurations on validation, will one unified config be used for replication claims, or station-specific configs with explicit justification?

## 2. Data / Configuration Consistency Questions

1. **Test-end date discrepancy (needs resolution).** 
   - `configs/project.yaml`: `test_end = 2021-03-31T23:00:00+05:45`
   - Actual processed data max timestamp: `2021-03-13 00:00:00+05:45` (both stations)
   - README/DATASET_CARD/BLUEPRINT describe test end as 2021-03-13.
   - **Recommendation (evidence-based):** align config to actual data end (`2021-03-13T00:00:00+05:45`) and document the reason.
2. **Train split start in config vs data start.** Config sets `train_start` to 2017-03-01 but data starts 2017-03-03 05:00 local. This is harmless but should be documented for precision.
3. **Coverage metadata detail.** `outputs/reports/data_audit.json` should be consulted when writing exact numeric coverage/gap claims; some fields were not fully summarized in docs.

## 3. Methodological Questions to Resolve Before Claims

1. **Primary model family for final claims.** Stage 1 baselines show RF competitive on validation pinball; replay experiments use LightGBM quantiles. The paper must justify why LightGBM is used for RQ2/RQ3 experiments (native missingness support, quantile outputs, retraining efficiency) without claiming it is universally best.
2. **Comparability caveat (LightGBM settings).** Baseline LightGBM uses 250 estimators (`baselines.py`); replay uses 200 (`replay.py`). Is this acceptable as documented implementation difference, or should it be harmonized for final experiments?
3. **Error-trigger semantics.** Legacy `error_triggered` uses tail-MAE baseline and ratio defaulting behavior that differs from seasonal/O O F variants. Which variant is scientifically interpretable as the main error-trigger policy?
4. **Drift detector sensitivity.** ADWIN produced few/no triggers in some embassy validation settings (n_fits=1 in tuning rows). Is `delta=0.002` appropriate, or should sensitivity be analyzed on validation only?
5. **Causal interpolation definition.** The implementation uses a causal decay-to-running-mean behavior for open gaps (not future-looking linear interpolation). The manuscript must describe this precisely to avoid overstating “interpolation.”
6. **KNN imputation in rolling replay.** KNN is fit on initial training features in replay; confirm this is the intended design for all refit steps (current code refits KNN on historical matrix during refits when `imputer=="knn"` — verify/document exact behavior in methods text).
7. **Outage realism.** Injected MCAR/block/outage scenarios are controlled stress tests; they are not claimed to mimic the true outage mechanism. The paper should state this limitation clearly.
8. **Static conformal validity assumptions.** The split-conformal interval uses a pre-evaluation calibration tail; under distribution shift, exchangeability assumptions may be weakened. ACI is included as an adaptive response, but limitations must be stated.

## 4. Statistical / Reporting Questions

1. **Uncertainty for validation comparisons.** Multi-seed runs will provide variability across random outage masks/seeds, but validation is a single calendar period. How will uncertainty be reported without over-interpreting it as generalization?
2. **Test-set inference plan.** Weekly block bootstrap is implemented (`src/evaluation/metrics.py`) but no script currently generates paired bootstrap comparisons for test results. Which model/policy pairs will be pre-specified for bootstrap comparison?
3. **Multiple comparisons.** If many policies/imputers/scenarios are compared, how will multiplicity be handled or acknowledged?
4. **Seasonal coverage claims.** Seasonal coverage is reported, but some seasons/windows may have small effective sample sizes. Minimum-support rules for seasonal claims are needed.
5. **Primary endpoint.** Mean pinball loss is plausible for quantile forecasts, but MAE is also reported. The paper must designate a primary endpoint before test evaluation.

## 5. External Validity / Data Provenance Questions

1. **License verification pending.** `DATASET_CARD.md` notes CC BY-SA was stated in project materials but not live-verified during offline run. Verify source license/terms before public release.
2. **External mirror cross-check not reproduced locally.** `scripts/audit_mirrors.py` exists, but external mirror repositories are not present locally. Prior mirror-based claims remain unverified locally.
3. **Generalization beyond two stations.** Both stations are in Kathmandu and correlated; replication is useful but not broad geographic validation.
4. **2020 regime shift attribution.** The decline/increase pattern is documented, but causal attribution to COVID-19 restrictions should be phrased cautiously unless supported by cited evidence.

## 6. Reproducibility / Implementation Items to Resolve

1. **Runner support for tuned policies.** `scripts/run_experiments.py` does not accept policy params/variants; `tune_error_policy.py` does. A minimal unified config-driven interface is needed for reproducible full validation.
2. **Test evaluation script/mode.** There is no dedicated frozen-test execution script. A one-shot, config-locked test runner should be added after selection is frozen.
3. **Artifact naming/schema stability.** Pilot/tuning CSV schemas differ slightly (`policy_variant` present only in tuning). Final schema should be standardized.
4. **Environment documentation.** Python/uv environment works locally (tests pass), but README should note the tested command/env details consistently (Windows/uv/Python 3.13.3).

## 7. Paper-Writing Questions (Need Verification)

1. **Citation verification.** No references should be cited as verified until original sources are read (including ADWIN, ACI, CQR, and any PM2.5/Kathmandu prior work).
2. **Novelty positioning.** Need a verified literature map to claim what is novel (joint causal imputation + outage injection + retraining + ACI under leakage-controlled PM2.5 forecasting).
3. **Ethics/data-use statement.** Confirm appropriate attribution and terms for using Open Data Nepal / U.S. diplomatic post data in a paper/repository.
4. **AI-assistance disclosure.** Ensure disclosure matches venue policy and repository README statement.

## 8. Immediate Next Questions for the User/PI (to decide before implementation)

- Should the full-validation matrix prioritize the reduced tuning subset (faster, directly comparable to tuning) or the full 5-imputer x 5-scenario matrix (more complete, costlier)?
- Is the primary endpoint mean pinball loss with ACI coverage constraint acceptable?
- Should embassy be treated as strict replication (same frozen config) rather than independently tuned?
- Should the config `test_end` be corrected now to `2021-03-13T00:00:00+05:45` for documentation consistency? (No test evaluation implied.)

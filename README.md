# Drift-Aware PM2.5 Forecasting Under Sensor Outages: Kathmandu

> **Project Status:** Data engineering, dataset audit, time-series validation, Stage 1 baselines (2019 validation), and Stage 8 validation pilot framework are implemented and verified. Final frozen test evaluation (2020–2021) is intentionally held untouched until experimental configuration is frozen.

## Research Question

> For 24-hour-ahead PM2.5 forecasting in Kathmandu under sensor outages and distribution shift, how do missing-data handling and model retraining policies jointly affect forecast quality, calibration, and computational cost?

Sub-questions:
1. **RQ1 (Baseline Selection):** Which forecasting model performs best on the 2019 validation period under natural gaps?
2. **RQ2 (Missingness & Imputation):** How do causal imputation strategies behave as outages grow in frequency and duration?
3. **RQ3 (Retraining & Calibration):** Can adaptive retraining policies (`error_triggered`, `drift_triggered` via ADWIN) match `monthly` retraining at lower computational cost, and does Adaptive Conformal Inference (ACI) maintain 90% interval coverage across seasons?

## Repository Structure

```text
├── configs/
│   └── project.yaml              # Paths, validity gates, splits, and experiment grids
├── data/
│   ├── raw/                      # Untouched Open Data Nepal / US Diplomatic Post CSVs
│   ├── interim/                  # Standardized multi-parameter Parquet
│   └── processed/                # Continuous hourly PM2.5 Parquet & DuckDB database
├── docs/
│   └── WORKSPACE_DISCOVERY.md    # Initial workspace & file reconciliation log
├── outputs/
│   ├── figures/                  # Audit and experiment diagnostic plots
│   ├── metrics/                  # Baseline and replay result CSVs
│   └── reports/                  # Generated audit markdown & JSON reports
├── scripts/
│   ├── audit_mirrors.py          # Phase 0 external mirror comparison script
│   ├── run_audit.py              # Raw CSV schema, quality, and gate audit
│   ├── run_ingest.py             # Ingestion -> Parquet + DuckDB pipeline
│   ├── run_baselines.py          # Stage 1 validation baselines (2019)
│   └── run_experiments.py        # Stage 8 imputation x outage x retraining replays
├── src/
│   ├── config.py                 # YAML config & root-relative path resolution
│   ├── data/                     # Audit & ingestion modules
│   ├── evaluation/               # Metrics, validation checks, conformal, replay engine
│   ├── features/                 # Strictly causal lag, rolling, and calendar features
│   ├── models/                   # Persistence, Seasonal Naive, SARIMA, Ridge, RF, LightGBM
│   ├── preprocessing/            # Causal imputers & controlled outage injector
│   └── visualization/            # Audit & experiment plotting
├── tests/                        # Automated pytest suite (unit + pipeline + leakage tests)
├── DATASET_CARD.md               # Verified data provenance, schema, limitations
├── PROJECT_BLUEPRINT.md          # Complete research design and roadmap
├── PROJECT_PROGRESS.md           # Verified milestone status and execution log
├── pyproject.toml
└── requirements.txt
```

## Setup & Reproduction

Requires Python 3.12+ (tested on Python 3.13.3 with `uv`).

```bash
uv venv .venv
.venv\Scripts\activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Place the two Open Data Nepal Kathmandu CSVs in `data/raw/` (see `DATASET_CARD.md` for filenames and SHA-256 checksums), then run from the repository root:

```bash
# 1. Audit raw datasets and generate figures/reports
python scripts/run_audit.py

# 2. Run ingestion -> Parquet & DuckDB (preserves missing values as NaN)
python scripts/run_ingest.py

# 3. Run Stage 1 baselines on 2019 validation (test split untouched)
python scripts/run_baselines.py

# 4. Run validation pilot across imputers, outages, retraining, and conformal calibration
python scripts/run_experiments.py --mode pilot --station phora_durbar

# 5. Run automated tests
pytest
```

## Methodology & Integrity Safeguards

- **No future leakage:** Imputers, feature engineering, scalers, conformal trackers, and drift detectors operate strictly causally (`<= issue_time`). Verified by future-perturbation invariance unit tests.
- **Chronological splits:** Train (`2017-03` to `2018-12`), Validation (`2019-01` to `2019-12`), Test (`2020-01` to `2021-03`). No random splitting.
- **Unmasked ground-truth scoring:** Controlled outages hide `pm25_input` (inputs and retraining labels), never evaluation targets.
- **Transparency on AI assistance:** Implementation, scaffolding, and documentation in this repository were developed with AI coding assistance and verified via automated tests and executed pipelines. All interpretations and academic submissions remain the author's responsibility.

*Research benchmark only; not intended for operational public-health advisories.*

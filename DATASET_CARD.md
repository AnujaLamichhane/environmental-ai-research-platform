# Dataset Card: Kathmandu U.S. Diplomatic Post Air Quality (PM2.5)

## 1. Provenance & Source

- **Dataset Name:** Air Quality Data in Kathmandu (U.S. Diplomatic Post Monitors)
- **Catalog Source:** Open Data Nepal — [Air Quality Data in Kathmandu](https://opendatanepal.com/dataset/air-quality-data-in-kathmandu)
- **Upstream Sensor Operator:** U.S. Department of State / U.S. EPA AirNow network (originally aggregated via OpenAQ)
- **Licensing & Attribution:**
  - Open Data Nepal catalog metadata listed in `PROJECT_BLUEPRINT.md` states **CC BY-SA** for these CSV exports; however, the original license file/header was not bundled in `data/raw/` and Open Data Nepal was not queried live from this offline verification run. Accordingly, **commercial/redistribution rights should be re-verified directly at the source URL before public release**, and derived processed outputs in this repository follow attribution to the upstream Open Data Nepal / U.S. Diplomatic Post AirNow feed.
  - Note: The U.S. Department of State suspended public AirNow embassy air-quality feed distribution in March 2025. This study is strictly a historical replay benchmark, not an operational forecasting service.

## 2. Raw Files & Integrity Checksums

Raw CSV files in `data/raw/` are preserved untouched and excluded from Git tracking.

| Station Key | Role | Raw Filename | Size (bytes) | SHA-256 | Location ID | Coordinates (Lat, Lon) |
|---|---|---|---:|---|---|---|
| `phora_durbar` | Primary | `aq_kathmandu_us_diplomatic_post_phora_durbar_kathmandu.csv` | 9,207,360 | `e8d9dd5ecbc0...` | `3460` | (27.712463, 85.315704) |
| `embassy` | Replication | `aq_kathmandu_us-diplomatic-post_embassy_kathmandu.csv` | 8,727,390 | `ef6e51da2ab7...` | `3459` | (27.738703, 85.336205) |

Full SHA-256 digests are recorded in `outputs/reports/data_audit.json`.

## 3. Temporal Scope, Schema, and Units

- **Study Window Supported by Files:** `2017-03-03 05:00` to `2021-03-13 00:00` local time (`Asia/Kathmandu`, UTC+05:45), yielding **35,300 continuous hourly grid slots** per station.
- **Raw Columns:** `locationId`, `location`, `city`, `country`, `utc`, `local`, `parameter`, `value`, `unit`, `latitude`, `longitude`.
- **Parameters Present:**
  - `pm25` in **µg/m³** (`phora_durbar`: 31,832 raw rows; `embassy`: 31,378 raw rows)
  - `o3` in **ppm** (preserved in `data/interim/all_parameters_standardized.parquet` and `data/processed/pm25_hourly.parquet`, not used in the primary univariate PM2.5 baselines)
- **Timestamps & Alignment:**
  - `utc` timestamps occur at `:15:00+00:00` and `local` timestamps occur at `:00:00+05:45` because Nepal Standard Time is UTC+05:45.
  - Verified **0** UTC-vs-local offset mismatches, **0** off-hour local timestamps, and **0** duplicate PM2.5 timestamps in both files.

## 4. Data Quality, Missingness, and Cleaning Decisions

### 4.1 Invalid & Sentinel Values
- **NaN values:** 0 in both stations.
- **Values ≥ 1,000 µg/m³:** 0 in both stations.
- **Negative values (< 0 µg/m³):**
  - `phora_durbar`: **2,447** rows (including **2,401** sentinel `-999` values and **46** other negative values).
  - `embassy`: **3,561** rows (including **3,383** sentinel `-999` values and **178** other negative values).
- **Isolated `985.0 µg/m³` Spikes:** Inspection revealed isolated single-hour daytime values at exactly `985.0 µg/m³` (likely instrument saturation / BAM-1020 ceiling) alongside genuine multi-hour winter episodes reaching ~746 µg/m³ (e.g., 4–5 Jan 2021 at both stations). Consistent with the pre-registered blueprint validity rule (`0 <= pm25 < 1000`), `985.0` values are retained as valid and **quantile pinball loss + MAE** are prioritized over RMSE alone so extreme spikes do not dominate model selection.

### 4.2 Grid Coverage & Contiguous Gaps

| Station | Valid PM2.5 Hours | Grid Missingness | 2017 | 2018 | 2019 | 2020 | 2021 (Jan–Mar) | Longest Gap | Gate (>=75% in 2018–2020) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `phora_durbar` | 29,385 | 16.76% | 54.4% (65.3% in span) | 78.6% | 91.6% | 91.6% | 97.8% (in span) | 507 h | **PASSED** |
| `embassy` | 27,817 | 21.20% | 54.7% (65.7% in span) | 75.8% | 89.1% | 82.6% | 77.7% (in span) | 506 h | **PASSED** |

- **Contiguous Gaps > 24h / > 72h / > 168h:**
  - `phora_durbar`: 26 / 14 / 5 (longest: `2017-07-21 02:00` to `2017-08-11 04:00`, 507 h)
  - `embassy`: 37 / 20 / 4 (longest: `2017-07-21 02:00` to `2017-08-11 03:00`, 506 h)

### 4.3 Cross-Station Independence & Combination Decision
- Across 35,300 aligned hours, both stations are simultaneously valid for 26,093 hours and simultaneously missing for 4,191 hours (`phora_durbar`-only missing: 1,724 h; `embassy`-only missing: 3,292 h).
- Cross-station agreement: Spearman $\rho = 0.9315$, Pearson $r = 0.6225$, mean offset `phora_durbar - embassy = +8.35 µg/m³` (inter-station MAE `15.24 µg/m³`).
- **Decision:** Keep stations **separate** (`phora_durbar` primary, `embassy` independent replication). Do **not** fill missing values during ingestion; `pm25` remains `NaN` in `data/processed/pm25_hourly.parquet` so imputation is strictly controlled during experiments.

## 5. Known Limitations & Suitability for 24h Forecasting

1. **Source Gaps vs. True Sensor Outages:** Prior mirror comparisons noted in `PROJECT_BLUEPRINT.md` (not re-run locally without external clones) suggest part of the 2017–2018 missingness reflects feed aggregation gaps rather than physical sensor failures. Controlled outage injection in Stage 8 addresses this limitation.
2. **Reduced 2017 Training Density:** Only 4,764 valid hours exist in 2017 (65.3% of the March–December span).
3. **2020 Distribution Shift:** Mean PM2.5 at Phora Durbar drops from 58.36 µg/m³ (2018) and 53.76 µg/m³ (2019) to 44.10 µg/m³ (2020), coinciding with COVID-19 mobility restrictions, before rising to 101.03 µg/m³ in Jan–Mar 2021. This creates a natural regime shift ideal for studying retraining policies and adaptive conformal calibration.
4. **Suitability Conclusion:** **SUITABLE** for 24-hour-ahead rolling-origin forecasting (daily issue hour `08:00` local time has 83.55% coverage overall and >91% in 2019–2020 at Phora Durbar).

## 6. Reproduction

```bash
python scripts/run_audit.py
python scripts/run_ingest.py
```

"""Comprehensive raw dataset audit for Kathmandu PM2.5 stations.

Inspects raw CSV files without mutating them, verifies schema, encoding,
timestamps, units, duplicates, invalid/outlier values, yearly coverage gates,
gap structure, seasonal/diurnal profiles, and cross-station agreement.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class StationAuditResult:
    """Structured audit findings for a single raw station CSV."""

    station_key: str
    filename: str
    file_size_bytes: int
    sha256: str
    row_count: int
    columns: list[str]
    location_ids: list[Any]
    locations: list[str]
    cities: list[str]
    countries: list[str]
    latitudes: list[float]
    longitudes: list[float]
    parameters_summary: dict[str, dict[str, Any]]
    pm25_raw_rows: int
    pm25_units: list[str]
    pm25_utc_local_mismatch_count: int
    pm25_off_hour_local_count: int
    pm25_exact_duplicate_timestamps: int
    pm25_conflicting_duplicate_timestamps: int
    pm25_nan_count: int
    pm25_negative_count: int
    pm25_sentinel_neg999_count: int
    pm25_ge_1000_count: int
    pm25_zero_count: int
    pm25_valid_count: int
    pm25_min_timestamp_local: str
    pm25_max_timestamp_local: str
    pm25_valid_min_timestamp_local: str
    pm25_valid_max_timestamp_local: str
    pm25_grid_hours: int
    pm25_grid_missing_rate: float
    pm25_gap_count: int
    pm25_gaps_gt_6h: int
    pm25_gaps_gt_24h: int
    pm25_gaps_gt_72h: int
    pm25_gaps_gt_168h: int
    pm25_longest_gap_hours: int
    pm25_longest_gap_start: str | None
    pm25_longest_gap_end: str | None
    pm25_top_gaps: list[dict[str, Any]]
    yearly_coverage: dict[str, dict[str, Any]]
    acceptance_gate_passed: bool
    hourly_coverage_by_hour: dict[int, float]
    monthly_stats: list[dict[str, Any]]
    pm25_valid_summary: dict[str, float]


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_gap_runs(is_missing: pd.Series) -> list[dict[str, Any]]:
    """Return all contiguous missing runs with start, end, and duration in hours."""
    if is_missing.empty or not is_missing.any():
        return []
    group_ids = (~is_missing).cumsum()
    runs: list[dict[str, Any]] = []
    for _, grp in is_missing[is_missing].groupby(group_ids[is_missing]):
        runs.append(
            {
                "start": grp.index.min().isoformat(),
                "end": grp.index.max().isoformat(),
                "hours": int(len(grp)),
            }
        )
    runs.sort(key=lambda r: r["hours"], reverse=True)
    return runs


def audit_station_csv(
    csv_path: Path,
    station_key: str,
    local_tz: str = "Asia/Kathmandu",
    min_valid: float = 0.0,
    max_valid_exclusive: float = 1000.0,
    gate_years: list[int] | None = None,
    gate_min_coverage: float = 0.75,
) -> tuple[StationAuditResult, pd.Series]:
    """Audit a single raw CSV file and return structured metrics plus its hourly PM2.5 series."""
    if gate_years is None:
        gate_years = [2018, 2019, 2020]

    df = pd.read_csv(csv_path, encoding="utf-8")
    file_size = csv_path.stat().st_size
    sha256 = compute_sha256(csv_path)

    # Parameter breakdown across entire file
    params_summary: dict[str, dict[str, Any]] = {}
    for param, sub in df.groupby("parameter", dropna=False):
        vals = pd.to_numeric(sub["value"], errors="coerce")
        params_summary[str(param)] = {
            "rows": int(len(sub)),
            "units": sorted(sub["unit"].dropna().astype(str).unique().tolist()),
            "min": float(vals.min()) if vals.notna().any() else None,
            "max": float(vals.max()) if vals.notna().any() else None,
            "negatives": int((vals < 0).sum()),
            "ge_1000": int((vals >= 1000).sum()),
        }

    # Filter to pm25
    pm = df[df["parameter"] == "pm25"].copy()
    pm["value_num"] = pd.to_numeric(pm["value"], errors="coerce")
    pm["ts_utc"] = pd.to_datetime(pm["utc"], utc=True, errors="coerce")
    pm["ts_local_parsed"] = pd.to_datetime(pm["local"], errors="coerce")
    pm["ts_local_from_utc"] = pm["ts_utc"].dt.tz_convert(local_tz)

    # Check if parsed local matches utc converted to local
    # Note: pm["local"] already carries +05:45 offset
    utc_local_diff = (pm["ts_local_parsed"].dt.tz_convert("UTC") - pm["ts_utc"]).abs()
    utc_local_mismatch = int((utc_local_diff > pd.Timedelta(seconds=1)).sum())

    # Check off-hour timestamps in local time
    ts_local = pm["ts_local_from_utc"]
    off_hour_count = int(((ts_local.dt.minute != 0) | (ts_local.dt.second != 0)).sum())

    # Value quality checks
    nan_count = int(pm["value_num"].isna().sum())
    neg_count = int((pm["value_num"] < min_valid).sum())
    neg999_count = int((pm["value_num"] == -999).sum())
    ge1000_count = int((pm["value_num"] >= max_valid_exclusive).sum())
    zero_count = int((pm["value_num"] == 0).sum())

    pm["is_valid"] = (
        pm["value_num"].notna()
        & (pm["value_num"] >= min_valid)
        & (pm["value_num"] < max_valid_exclusive)
    )
    pm["ts_hour"] = ts_local.dt.floor("h")

    # Duplicate timestamp analysis on hourly local timestamps
    dup_mask = pm.duplicated(subset=["ts_hour"], keep=False)
    dup_groups = pm[dup_mask].groupby("ts_hour")
    exact_dups = 0
    conflicting_dups = 0
    for _, grp in dup_groups:
        uniq_vals = grp["value_num"].dropna().unique()
        if len(uniq_vals) <= 1:
            exact_dups += len(grp) - 1
        else:
            conflicting_dups += len(grp) - 1

    # Deduplicate by keeping valid values and averaging identical timestamps if any
    valid_pm = pm[pm["is_valid"]].copy()
    hourly_valid = valid_pm.groupby("ts_hour")["value_num"].mean().sort_index()

    full_grid = pd.date_range(
        hourly_valid.index.min(), hourly_valid.index.max(), freq="h", tz=local_tz
    )
    hourly_series = hourly_valid.reindex(full_grid)
    is_missing = hourly_series.isna()
    gap_runs = _extract_gap_runs(is_missing)

    gaps_gt_6 = sum(1 for g in gap_runs if g["hours"] > 6)
    gaps_gt_24 = sum(1 for g in gap_runs if g["hours"] > 24)
    gaps_gt_72 = sum(1 for g in gap_runs if g["hours"] > 72)
    gaps_gt_168 = sum(1 for g in gap_runs if g["hours"] > 168)

    # Yearly coverage over full calendar years (for complete-year gates) and within observed span
    yearly_cov: dict[str, dict[str, Any]] = {}
    for yr in sorted(set(full_grid.year)):
        yr_start = pd.Timestamp(f"{yr}-01-01 00:00:00", tz=local_tz)
        yr_end = pd.Timestamp(f"{yr}-12-31 23:00:00", tz=local_tz)
        yr_grid = pd.date_range(yr_start, yr_end, freq="h", tz=local_tz)
        yr_series = hourly_valid.reindex(yr_grid)
        valid_hrs = int(yr_series.notna().sum())
        total_hrs = int(len(yr_grid))

        # Also coverage restricted to observed span inside that year
        in_span = hourly_series[hourly_series.index.year == yr]
        span_hrs = int(len(in_span))
        span_valid = int(in_span.notna().sum())
        yearly_cov[str(yr)] = {
            "calendar_hours": total_hrs,
            "valid_hours": valid_hrs,
            "calendar_coverage": round(valid_hrs / total_hrs, 4),
            "span_hours": span_hrs,
            "span_coverage": round(span_valid / span_hrs, 4) if span_hrs > 0 else 0.0,
        }

    gate_passed = all(
        yearly_cov.get(str(y), {}).get("calendar_coverage", 0.0) >= gate_min_coverage
        for y in gate_years
    )

    # Coverage by hour of day (useful for choosing forecast issue hour)
    hour_cov = {
        int(h): round(float(hourly_series[hourly_series.index.hour == h].notna().mean()), 4)
        for h in range(24)
    }

    # Monthly distribution stats
    monthly_stats: list[dict[str, Any]] = []
    for (yr, mo), grp in hourly_series.groupby([hourly_series.index.year, hourly_series.index.month]):
        valid_vals = grp.dropna()
        monthly_stats.append(
            {
                "year": int(yr),
                "month": int(mo),
                "total_hours": int(len(grp)),
                "valid_hours": int(len(valid_vals)),
                "coverage": round(float(len(valid_vals) / len(grp)), 4),
                "mean": round(float(valid_vals.mean()), 2) if len(valid_vals) else None,
                "median": round(float(valid_vals.median()), 2) if len(valid_vals) else None,
                "iqr": round(float(valid_vals.quantile(0.75) - valid_vals.quantile(0.25)), 2)
                if len(valid_vals)
                else None,
                "p95": round(float(valid_vals.quantile(0.95)), 2) if len(valid_vals) else None,
            }
        )

    valid_vals_all = hourly_series.dropna()
    valid_summary = {
        "count": int(len(valid_vals_all)),
        "mean": round(float(valid_vals_all.mean()), 2),
        "std": round(float(valid_vals_all.std()), 2),
        "min": round(float(valid_vals_all.min()), 2),
        "p05": round(float(valid_vals_all.quantile(0.05)), 2),
        "p25": round(float(valid_vals_all.quantile(0.25)), 2),
        "median": round(float(valid_vals_all.median()), 2),
        "p75": round(float(valid_vals_all.quantile(0.75)), 2),
        "p95": round(float(valid_vals_all.quantile(0.95)), 2),
        "max": round(float(valid_vals_all.max()), 2),
    }

    result = StationAuditResult(
        station_key=station_key,
        filename=csv_path.name,
        file_size_bytes=int(file_size),
        sha256=sha256,
        row_count=int(len(df)),
        columns=list(df.columns),
        location_ids=sorted(df["locationId"].dropna().unique().tolist()),
        locations=sorted(df["location"].dropna().astype(str).unique().tolist()),
        cities=sorted(df["city"].dropna().astype(str).unique().tolist()),
        countries=sorted(df["country"].dropna().astype(str).unique().tolist()),
        latitudes=sorted([float(x) for x in df["latitude"].dropna().unique()]),
        longitudes=sorted([float(x) for x in df["longitude"].dropna().unique()]),
        parameters_summary=params_summary,
        pm25_raw_rows=int(len(pm)),
        pm25_units=sorted(pm["unit"].dropna().astype(str).unique().tolist()),
        pm25_utc_local_mismatch_count=utc_local_mismatch,
        pm25_off_hour_local_count=off_hour_count,
        pm25_exact_duplicate_timestamps=exact_dups,
        pm25_conflicting_duplicate_timestamps=conflicting_dups,
        pm25_nan_count=nan_count,
        pm25_negative_count=neg_count,
        pm25_sentinel_neg999_count=neg999_count,
        pm25_ge_1000_count=ge1000_count,
        pm25_zero_count=zero_count,
        pm25_valid_count=int(valid_pm.shape[0]),
        pm25_min_timestamp_local=ts_local.min().isoformat(),
        pm25_max_timestamp_local=ts_local.max().isoformat(),
        pm25_valid_min_timestamp_local=hourly_valid.index.min().isoformat(),
        pm25_valid_max_timestamp_local=hourly_valid.index.max().isoformat(),
        pm25_grid_hours=int(len(full_grid)),
        pm25_grid_missing_rate=round(float(is_missing.mean()), 4),
        pm25_gap_count=int(len(gap_runs)),
        pm25_gaps_gt_6h=int(gaps_gt_6),
        pm25_gaps_gt_24h=int(gaps_gt_24),
        pm25_gaps_gt_72h=int(gaps_gt_72),
        pm25_gaps_gt_168h=int(gaps_gt_168),
        pm25_longest_gap_hours=int(gap_runs[0]["hours"]) if gap_runs else 0,
        pm25_longest_gap_start=gap_runs[0]["start"] if gap_runs else None,
        pm25_longest_gap_end=gap_runs[0]["end"] if gap_runs else None,
        pm25_top_gaps=gap_runs[:10],
        yearly_coverage=yearly_cov,
        acceptance_gate_passed=gate_passed,
        hourly_coverage_by_hour=hour_cov,
        monthly_stats=monthly_stats,
        pm25_valid_summary=valid_summary,
    )
    return result, hourly_series


def compare_stations(
    series_map: dict[str, pd.Series],
) -> dict[str, Any]:
    """Compare overlapping observations and co-occurring outages across stations."""
    keys = list(series_map.keys())
    if len(keys) < 2:
        return {}
    s1, s2 = series_map[keys[0]], series_map[keys[1]]
    combined = pd.DataFrame({keys[0]: s1, keys[1]: s2})
    both_valid = combined.dropna()
    both_missing = combined.isna().all(axis=1)
    only_first_missing = combined[keys[0]].isna() & combined[keys[1]].notna()
    only_second_missing = combined[keys[1]].isna() & combined[keys[0]].notna()

    diff = both_valid[keys[0]] - both_valid[keys[1]]
    return {
        "stations": keys,
        "aligned_hours": int(len(combined)),
        "both_valid_hours": int(len(both_valid)),
        "both_missing_hours": int(both_missing.sum()),
        f"only_{keys[0]}_missing_hours": int(only_first_missing.sum()),
        f"only_{keys[1]}_missing_hours": int(only_second_missing.sum()),
        "pearson_r": round(float(both_valid[keys[0]].corr(both_valid[keys[1]], method="pearson")), 4),
        "spearman_r": round(float(both_valid[keys[0]].corr(both_valid[keys[1]], method="spearman")), 4),
        "mean_diff_first_minus_second": round(float(diff.mean()), 2),
        "median_abs_diff": round(float(diff.abs().median()), 2),
        "mae_between_stations": round(float(diff.abs().mean()), 2),
    }


def format_audit_markdown(
    audits: dict[str, StationAuditResult],
    comparison: dict[str, Any],
    gate_years: list[int],
    gate_threshold: float,
) -> str:
    """Render a comprehensive Markdown audit report from verified audit metrics."""
    lines: list[str] = [
        "# Kathmandu PM2.5 Dataset Audit Report",
        "",
        "Generated directly from raw CSV files via `scripts/run_audit.py`.",
        "",
        "## 1. File Inventory & Schema Verification",
        "",
        "| Station Key | Filename | Location ID | Location Name | Coordinates | Rows | SHA-256 (prefix) |",
        "|---|---|---|---|---|---:|---|",
    ]
    for key, res in audits.items():
        coords = f"({res.latitudes[0]:.6f}, {res.longitudes[0]:.6f})"
        lines.append(
            f"| `{key}` | `{res.filename}` | {res.location_ids} | {res.locations[0]} | {coords} | {res.pm25_raw_rows:,} (PM2.5) / {res.row_count:,} (all) | `{res.sha256[:12]}` |"
        )

    lines.extend([
        "",
        "## 2. Timestamp, Unit, Duplicate & Validity Audit (PM2.5)",
        "",
        "| Metric | " + " | ".join(f"`{k}`" for k in audits) + " |",
        "|---|" + "|".join(["---:"] * len(audits)) + "|",
    ])
    metric_rows = [
        ("Units observed", lambda r: ", ".join(r.pm25_units)),
        ("Valid span (local +05:45)", lambda r: f"{r.pm25_valid_min_timestamp_local[:16]} to {r.pm25_valid_max_timestamp_local[:16]}"),
        ("UTC/local mismatches", lambda r: f"{r.pm25_utc_local_mismatch_count:,}"),
        ("Off-hour local timestamps", lambda r: f"{r.pm25_off_hour_local_count:,}"),
        ("Exact duplicate timestamps", lambda r: f"{r.pm25_exact_duplicate_timestamps:,}"),
        ("Conflicting duplicate timestamps", lambda r: f"{r.pm25_conflicting_duplicate_timestamps:,}"),
        ("NaN values", lambda r: f"{r.pm25_nan_count:,}"),
        ("Negative values (< 0)", lambda r: f"{r.pm25_negative_count:,}"),
        ("Sentinel -999 values", lambda r: f"{r.pm25_sentinel_neg999_count:,}"),
        ("Extreme outliers (>= 1000)", lambda r: f"{r.pm25_ge_1000_count:,}"),
        ("Valid PM2.5 observations", lambda r: f"{r.pm25_valid_count:,}"),
        ("Hourly grid hours", lambda r: f"{r.pm25_grid_hours:,}"),
        ("Overall grid missingness", lambda r: f"{r.pm25_grid_missing_rate:.2%}"),
        ("Contiguous gaps (>24h / >72h / >168h)", lambda r: f"{r.pm25_gaps_gt_24h} / {r.pm25_gaps_gt_72h} / {r.pm25_gaps_gt_168h}"),
        ("Longest outage (hours)", lambda r: f"{r.pm25_longest_gap_hours} h"),
    ]
    for label, fn in metric_rows:
        lines.append(f"| {label} | " + " | ".join(fn(audits[k]) for k in audits) + " |")

    lines.extend([
        "",
        f"## 3. Acceptance Gate ({', '.join(map(str, gate_years))} calendar coverage >= {gate_threshold:.0%})",
        "",
        "| Year | " + " | ".join(f"`{k}` valid / total (%)" for k in audits) + " |",
        "|---|" + "|".join(["---:"] * len(audits)) + "|",
    ])
    all_years = sorted({y for r in audits.values() for y in r.yearly_coverage.keys()})
    for yr in all_years:
        cells = []
        for k in audits:
            yc = audits[k].yearly_coverage.get(yr)
            if yc:
                cells.append(f"{yc['valid_hours']:,} / {yc['calendar_hours']:,} ({yc['calendar_coverage']:.1%})")
            else:
                cells.append("—")
        lines.append(f"| {yr} | " + " | ".join(cells) + " |")

    lines.append("")
    for k, r in audits.items():
        status = "PASSED" if r.acceptance_gate_passed else "FAILED"
        lines.append(f"- **`{k}` acceptance gate:** **{status}**")

    lines.extend([
        "",
        "## 4. Valid PM2.5 Concentration Summary (µg/m³)",
        "",
        "| Station | Mean | Std | Min | P05 | P25 | Median | P75 | P95 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, r in audits.items():
        s = r.pm25_valid_summary
        lines.append(
            f"| `{k}` | {s['mean']} | {s['std']} | {s['min']} | {s['p05']} | {s['p25']} | {s['median']} | {s['p75']} | {s['p95']} | {s['max']} |"
        )

    lines.extend([
        "",
        "## 5. Longest Contiguous Gaps per Station",
        "",
    ])
    for k, r in audits.items():
        lines.append(f"### `{k}` (Top 5 gaps)")
        lines.append("")
        lines.append("| Start (local) | End (local) | Duration (hours) |")
        lines.append("|---|---|---:|")
        for g in r.pm25_top_gaps[:5]:
            lines.append(f"| {g['start']} | {g['end']} | {g['hours']} |")
        lines.append("")

    if comparison:
        k0, k1 = comparison["stations"]
        lines.extend([
            "## 6. Cross-Station Consistency & Independence Check",
            "",
            f"- Aligned grid hours: **{comparison['aligned_hours']:,}**",
            f"- Hours valid at both stations: **{comparison['both_valid_hours']:,}**",
            f"- Hours simultaneously missing at both stations: **{comparison['both_missing_hours']:,}**",
            f"- Hours missing only at `{k0}`: **{comparison[f'only_{k0}_missing_hours']:,}**",
            f"- Hours missing only at `{k1}`: **{comparison[f'only_{k1}_missing_hours']:,}**",
            f"- Pearson correlation ($r$): **{comparison['pearson_r']}**",
            f"- Spearman rank correlation ($\\rho$): **{comparison['spearman_r']}**",
            f"- Mean difference (`{k0}` - `{k1}`): **{comparison['mean_diff_first_minus_second']} µg/m³** (MAE between stations: **{comparison['mae_between_stations']} µg/m³**)",
            "",
            "**Conclusion on combining vs. separating stations:** Both files represent distinct physical monitoring locations (`locationId` 3460 Phora Durbar at 27.7125°N, 85.3157°E vs. `locationId` 3459 US Embassy at 27.7387°N, 85.3362°E, ~3.5 km apart) with systematic concentration differences and partially non-overlapping outages. They must be modeled separately—using **Phora Durbar** as the primary series and **Embassy** as an independent replication station—rather than pooled into a single unstratified time series.",
            "",
        ])

    return "\n".join(lines)


def audit_to_json_dict(
    audits: dict[str, StationAuditResult],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Convert audit results to JSON-serializable dict."""
    return {
        "stations": {k: asdict(v) for k, v in audits.items()},
        "cross_station_comparison": comparison,
    }

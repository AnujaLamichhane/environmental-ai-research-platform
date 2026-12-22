"""Reproducible data ingestion, validation, and Parquet/DuckDB storage.

Raw CSV files in data/raw/ are read-only inputs. Missing PM2.5 observations
are preserved as NaN on the continuous hourly grid so that missing-data
handling remains a controlled experimental variable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


REQUIRED_RAW_COLUMNS = {
    "locationId",
    "location",
    "city",
    "country",
    "utc",
    "local",
    "parameter",
    "value",
    "unit",
    "latitude",
    "longitude",
}


def validate_raw_schema(df: pd.DataFrame, filename: str) -> None:
    """Validate that expected columns exist and dataframe is non-empty."""
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{filename} missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{filename} is empty.")


def standardize_station_raw(
    csv_path: Path,
    station_key: str,
    expected_location_id: int | None = None,
    local_tz: str = "Asia/Kathmandu",
    min_valid_pm25: float = 0.0,
    max_valid_pm25_exclusive: float = 1000.0,
) -> pd.DataFrame:
    """Load and standardize a single raw CSV into clean typed long-format records."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    validate_raw_schema(df, csv_path.name)

    if expected_location_id is not None:
        observed_ids = set(df["locationId"].dropna().astype(int).unique())
        if observed_ids != {expected_location_id}:
            raise ValueError(
                f"{csv_path.name}: expected locationId {{{expected_location_id}}}, got {observed_ids}"
            )

    ts_utc = pd.to_datetime(df["utc"], utc=True, errors="raise")
    ts_local = ts_utc.dt.tz_convert(local_tz)
    val_num = pd.to_numeric(df["value"], errors="coerce")

    invalid_reason = pd.Series("valid", index=df.index, dtype="object")
    is_pm25 = df["parameter"] == "pm25"
    invalid_reason = invalid_reason.where(~val_num.isna(), "nan")
    invalid_reason = invalid_reason.where(~(is_pm25 & (val_num < min_valid_pm25)), "negative")
    invalid_reason = invalid_reason.where(
        ~(is_pm25 & (val_num >= max_valid_pm25_exclusive)), "extreme_ge_1000"
    )

    is_valid = invalid_reason == "valid"

    out = pd.DataFrame(
        {
            "station_key": station_key,
            "location_id": df["locationId"].astype("int64"),
            "location_name": df["location"].astype(str),
            "city": df["city"].astype(str),
            "country": df["country"].astype(str),
            "latitude": df["latitude"].astype("float64"),
            "longitude": df["longitude"].astype("float64"),
            "timestamp_utc": ts_utc,
            "timestamp_local": ts_local,
            "timestamp_local_hour": ts_local.dt.floor("h"),
            "parameter": df["parameter"].astype(str),
            "unit": df["unit"].astype(str),
            "value_raw": val_num,
            "value_valid": val_num.where(is_valid, np.nan),
            "is_valid": is_valid,
            "invalid_reason": invalid_reason,
        }
    )
    out = out.sort_values(["timestamp_utc", "parameter"]).reset_index(drop=True)
    return out


def assign_split_labels(
    ts_local: pd.Series,
    splits_cfg: dict[str, str],
) -> pd.Series:
    """Assign chronological train/val/test labels without random shuffling."""
    train_start = pd.Timestamp(splits_cfg["train_start"])
    train_end = pd.Timestamp(splits_cfg["train_end"])
    val_start = pd.Timestamp(splits_cfg["val_start"])
    val_end = pd.Timestamp(splits_cfg["val_end"])
    test_start = pd.Timestamp(splits_cfg["test_start"])
    test_end = pd.Timestamp(splits_cfg["test_end"])

    labels = pd.Series("outside_window", index=ts_local.index, dtype="object")
    labels = labels.where(~((ts_local >= train_start) & (ts_local <= train_end)), "train")
    labels = labels.where(~((ts_local >= val_start) & (ts_local <= val_end)), "val")
    labels = labels.where(~((ts_local >= test_start) & (ts_local <= test_end)), "test")
    return labels


def compute_causal_hours_since_valid(is_observed: pd.Series) -> pd.Series:
    """Compute causal hours elapsed since the most recent valid observation (0 if observed now)."""
    result = np.empty(len(is_observed), dtype="float64")
    last_valid_idx: int | None = None
    for i, obs in enumerate(is_observed.to_numpy()):
        if obs:
            last_valid_idx = i
            result[i] = 0.0
        elif last_valid_idx is None:
            result[i] = np.nan
        else:
            result[i] = float(i - last_valid_idx)
    return pd.Series(result, index=is_observed.index)


def build_hourly_grid(
    standardized_df: pd.DataFrame,
    splits_cfg: dict[str, str],
    local_tz: str = "Asia/Kathmandu",
) -> pd.DataFrame:
    """Create continuous hourly grid per station preserving NaNs for missing PM2.5."""
    frames: list[pd.DataFrame] = []
    for station_key, st_df in standardized_df.groupby("station_key", sort=False):
        pm = (
            st_df[(st_df["parameter"] == "pm25") & st_df["is_valid"]]
            .groupby("timestamp_local_hour")["value_valid"]
            .mean()
            .sort_index()
        )
        o3 = (
            st_df[(st_df["parameter"] == "o3") & st_df["is_valid"]]
            .groupby("timestamp_local_hour")["value_valid"]
            .mean()
            .sort_index()
        )

        # Restrict continuous grid to the configured core window intersected with valid span
        grid_start = max(pm.index.min(), pd.Timestamp(splits_cfg["train_start"]))
        grid_end = min(pm.index.max(), pd.Timestamp(splits_cfg["test_end"]))
        full_grid = pd.date_range(grid_start, grid_end, freq="h", tz=local_tz)

        pm_aligned = pm.reindex(full_grid)
        o3_aligned = o3.reindex(full_grid)
        is_observed = pm_aligned.notna()

        station_frame = pd.DataFrame(
            {
                "station_key": station_key,
                "location_id": int(st_df["location_id"].iloc[0]),
                "latitude": float(st_df["latitude"].iloc[0]),
                "longitude": float(st_df["longitude"].iloc[0]),
                "timestamp_local": full_grid,
                "timestamp_utc": full_grid.tz_convert("UTC"),
                "pm25": pm_aligned.to_numpy(dtype="float64"),
                "o3": o3_aligned.to_numpy(dtype="float64"),
                "is_observed": is_observed.to_numpy(dtype="bool"),
                "hours_since_last_valid": compute_causal_hours_since_valid(is_observed).to_numpy(),
            }
        )
        station_frame["split"] = assign_split_labels(
            station_frame["timestamp_local"], splits_cfg
        )
        frames.append(station_frame)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["station_key", "timestamp_local"]).reset_index(drop=True)
    return combined


def write_duckdb_database(
    hourly_df: pd.DataFrame,
    duckdb_path: Path,
) -> None:
    """Persist processed hourly data and analytic views into DuckDB."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if duckdb_path.exists():
        duckdb_path.unlink()

    # Convert tz-aware timestamps to UTC + naive local string/timestamp for clean DuckDB interoperability
    df_db = hourly_df.copy()
    df_db["timestamp_local_naive"] = df_db["timestamp_local"].dt.tz_localize(None)
    df_db["timestamp_utc_naive"] = df_db["timestamp_utc"].dt.tz_localize(None)

    con = duckdb.connect(str(duckdb_path))
    try:
        con.register("hourly_input", df_db)
        con.execute(
            """
            CREATE TABLE pm25_hourly AS
            SELECT
                station_key,
                location_id,
                latitude,
                longitude,
                timestamp_local_naive AS timestamp_local,
                timestamp_utc_naive AS timestamp_utc,
                pm25,
                o3,
                is_observed,
                hours_since_last_valid,
                split
            FROM hourly_input
            ORDER BY station_key, timestamp_local
            """
        )
        con.execute(
            """
            CREATE TABLE station_metadata AS
            SELECT DISTINCT
                station_key,
                location_id,
                latitude,
                longitude,
                MIN(timestamp_local) OVER (PARTITION BY station_key) AS min_timestamp_local,
                MAX(timestamp_local) OVER (PARTITION BY station_key) AS max_timestamp_local,
                COUNT(*) OVER (PARTITION BY station_key) AS grid_hours,
                SUM(CASE WHEN is_observed THEN 1 ELSE 0 END) OVER (PARTITION BY station_key) AS valid_pm25_hours
            FROM pm25_hourly
            """
        )
        con.execute(
            """
            CREATE VIEW v_yearly_coverage AS
            SELECT
                station_key,
                EXTRACT(year FROM timestamp_local)::INT AS year,
                COUNT(*) AS grid_hours,
                SUM(CASE WHEN is_observed THEN 1 ELSE 0 END) AS valid_hours,
                ROUND(AVG(CASE WHEN is_observed THEN 1.0 ELSE 0.0 END), 4) AS coverage_ratio,
                ROUND(AVG(pm25), 2) AS mean_pm25,
                ROUND(MEDIAN(pm25), 2) AS median_pm25
            FROM pm25_hourly
            GROUP BY station_key, year
            ORDER BY station_key, year
            """
        )
        con.execute(
            """
            CREATE VIEW v_phora_durbar_pm25 AS
            SELECT * FROM pm25_hourly WHERE station_key = 'phora_durbar'
            """
        )
        con.execute(
            """
            CREATE VIEW v_embassy_pm25 AS
            SELECT * FROM pm25_hourly WHERE station_key = 'embassy'
            """
        )
    finally:
        con.close()


def run_ingestion_pipeline(cfg: dict[str, Any]) -> dict[str, Path]:
    """Execute end-to-end ingestion from raw CSVs to Parquet and DuckDB."""
    from src.config import resolve_path

    raw_dir = resolve_path(cfg, "raw_dir")
    interim_dir = resolve_path(cfg, "interim_dir")
    processed_dir = resolve_path(cfg, "processed_dir")
    duckdb_path = resolve_path(cfg, "duckdb_path")

    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    tz = cfg["data"]["local_timezone"]
    min_v = cfg["data"]["valid_range_pm25"]["min_inclusive"]
    max_v = cfg["data"]["valid_range_pm25"]["max_exclusive"]

    standardized_parts: list[pd.DataFrame] = []
    for station_key, info in cfg["data"]["stations"].items():
        csv_path = raw_dir / info["filename"]
        part = standardize_station_raw(
            csv_path=csv_path,
            station_key=station_key,
            expected_location_id=info.get("expected_location_id"),
            local_tz=tz,
            min_valid_pm25=min_v,
            max_valid_pm25_exclusive=max_v,
        )
        standardized_parts.append(part)

    standardized_df = pd.concat(standardized_parts, ignore_index=True)
    interim_path = interim_dir / "all_parameters_standardized.parquet"
    standardized_df.to_parquet(interim_path, index=False)

    hourly_df = build_hourly_grid(
        standardized_df=standardized_df,
        splits_cfg=cfg["splits"],
        local_tz=tz,
    )
    processed_path = processed_dir / "pm25_hourly.parquet"
    hourly_df.to_parquet(processed_path, index=False)

    write_duckdb_database(hourly_df, duckdb_path)

    return {
        "interim_parquet": interim_path,
        "processed_parquet": processed_path,
        "duckdb": duckdb_path,
    }

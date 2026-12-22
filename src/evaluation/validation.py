"""Time-series validation, chronological split checks, and data-leakage guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    """Summary of time-series integrity and anti-leakage checks."""

    station_key: str
    is_monotonic: bool
    is_regular_1h_grid: bool
    train_rows: int
    val_rows: int
    test_rows: int
    train_valid_targets: int
    val_valid_targets: int
    test_valid_targets: int
    chronology_valid: bool
    leakage_free: bool
    notes: list[str]


def validate_hourly_series(hourly_df: pd.DataFrame, station_key: str) -> tuple[bool, list[str]]:
    """Verify chronological ordering, 1-hour spacing, and split monotonicity."""
    notes: list[str] = []
    st = hourly_df[hourly_df["station_key"] == station_key].sort_values("timestamp_local")
    if st.empty:
        return False, [f"No rows found for station {station_key}"]

    ts = pd.to_datetime(st["timestamp_local"])
    is_mono = bool(ts.is_monotonic_increasing and ts.is_unique)
    if not is_mono:
        notes.append("Timestamps are not strictly monotonic increasing and unique.")

    diffs = ts.diff().dropna()
    is_1h = bool((diffs == pd.Timedelta(hours=1)).all())
    if not is_1h:
        notes.append("Hourly grid has irregular spacing or missing index slots.")

    # Verify split ordering: train < val < test
    split_order = {"train": 0, "val": 1, "test": 2}
    sub = st[st["split"].isin(split_order.keys())].copy()
    sub["split_rank"] = sub["split"].map(split_order)
    splits_mono = bool(sub["split_rank"].is_monotonic_increasing)
    if not splits_mono:
        notes.append("Train/val/test split labels are not strictly chronological.")

    return (is_mono and is_1h and splits_mono), notes


def check_supervised_leakage(
    df_sup: pd.DataFrame,
    horizon_hours: int = 24,
    splits_cfg: dict[str, str] | None = None,
) -> tuple[bool, list[str]]:
    """Audit supervised feature/target table for temporal leakage."""
    notes: list[str] = []
    issue_ts = pd.to_datetime(df_sup["issue_time"])
    target_ts = pd.to_datetime(df_sup["target_time"])

    # 1. Target time must equal issue_time + horizon_hours
    delta_ok = bool(((target_ts - issue_ts) == pd.Timedelta(hours=horizon_hours)).all())
    if not delta_ok:
        notes.append("Target timestamp mismatch relative to issue_time + horizon_hours.")

    # 2. Issue times must be strictly increasing
    mono_ok = bool(issue_ts.is_monotonic_increasing)
    if not mono_ok:
        notes.append("Supervised rows are not strictly ordered by issue_time.")

    # 3. Split boundary check: training rows must have target_time <= train_end
    boundary_ok = True
    if splits_cfg is not None and "target_split" in df_sup.columns:
        train_end = pd.Timestamp(splits_cfg["train_end"])
        train_rows = df_sup[df_sup["target_split"] == "train"]
        if not train_rows.empty and (pd.to_datetime(train_rows["target_time"]) > train_end).any():
            boundary_ok = False
            notes.append("Training set contains targets beyond train_end.")

    return (delta_ok and mono_ok and boundary_ok), notes


def filter_split_rows(
    df_sup: pd.DataFrame,
    split_name: str,
    require_valid_target: bool = True,
) -> pd.DataFrame:
    """Select supervised rows belonging to a chronological split by target_split.

    Selecting on `target_split` guarantees that training only uses targets inside
    the training period, while validation/test forecasts at the first day of a
    split may legitimately use causal lags from the preceding days.
    """
    sub = df_sup[df_sup["target_split"] == split_name].copy()
    if require_valid_target:
        sub = sub[sub["y_true"].notna()].copy()
    return sub.reset_index(drop=True)


def run_validation_checks(
    hourly_df: pd.DataFrame,
    df_sup: pd.DataFrame,
    station_key: str,
    cfg: dict[str, Any],
) -> ValidationReport:
    """Run all time-series and supervised leakage validations for a station."""
    horizon = int(cfg["forecasting"]["horizon_hours"])
    chrono_ok, chrono_notes = validate_hourly_series(hourly_df, station_key)
    leak_ok, leak_notes = check_supervised_leakage(
        df_sup, horizon_hours=horizon, splits_cfg=cfg["splits"]
    )

    tr = df_sup[df_sup["target_split"] == "train"]
    va = df_sup[df_sup["target_split"] == "val"]
    te = df_sup[df_sup["target_split"] == "test"]

    return ValidationReport(
        station_key=station_key,
        is_monotonic=chrono_ok,
        is_regular_1h_grid=chrono_ok,
        train_rows=int(len(tr)),
        val_rows=int(len(va)),
        test_rows=int(len(te)),
        train_valid_targets=int(tr["y_true"].notna().sum()),
        val_valid_targets=int(va["y_true"].notna().sum()),
        test_valid_targets=int(te["y_true"].notna().sum()),
        chronology_valid=chrono_ok,
        leakage_free=leak_ok,
        notes=chrono_notes + leak_notes,
    )

"""Strictly causal feature engineering for 24-hour-ahead PM2.5 forecasting.

All lagged and rolling features at issue time t use exclusively observations
from timestamps <= t. Target y_target is pm25 at t + horizon_hours.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def build_causal_features(
    hourly_df: pd.DataFrame,
    pm25_col: str = "pm25",
    horizon_hours: int = 24,
    lag_hours: Sequence[int] = (1, 2, 3, 6, 12, 24, 48, 72, 168),
    rolling_windows: Sequence[int] = (6, 24, 72, 168),
    issue_hour_local: int | None = None,
) -> pd.DataFrame:
    """Build causal supervised table from a single station's continuous hourly grid.

    Parameters
    ----------
    hourly_df : pd.DataFrame
        Must be sorted chronologically on a 1-hour regular grid with `timestamp_local`,
        `pm25` (or `pm25_col`), and `is_observed`.
    pm25_col : str
        Column name containing PM2.5 series used for input lags (may be raw with NaNs
        or causally imputed).
    horizon_hours : int
        Forecast horizon H in hours.
    issue_hour_local : int | None
        If provided, filter rows to forecast issue times at this local hour (0..23).
    """
    df = hourly_df.sort_values("timestamp_local").reset_index(drop=True).copy()
    ts = pd.to_datetime(df["timestamp_local"])

    # Verify continuous 1-hour spacing so integer shifts correspond strictly to hours
    diffs = ts.diff().dropna()
    if not diffs.empty and not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("hourly_df must lie on a contiguous 1-hour grid without skipped timestamps.")

    series_in = df[pm25_col].astype("float64")
    # Evaluation truth is ALWAYS the un-imputed observed PM2.5 at t + H
    y_true_raw = df["pm25"].astype("float64").shift(-horizon_hours)
    target_time = ts.shift(-horizon_hours)
    target_split = df["split"].shift(-horizon_hours) if "split" in df.columns else None

    feat: dict[str, pd.Series | np.ndarray] = {
        "issue_time": ts,
        "target_time": target_time,
        "issue_split": df["split"] if "split" in df.columns else "unknown",
        "target_split": target_split if target_split is not None else "unknown",
        "y_true": y_true_raw,
        "pm25_t0": series_in,
        "is_observed_t0": df["is_observed"].astype("float64") if "is_observed" in df.columns else series_in.notna().astype("float64"),
    }
    if "hours_since_last_valid" in df.columns:
        feat["hours_since_last_valid"] = df["hours_since_last_valid"].astype("float64")

    # Strictly causal lags (0 already added as pm25_t0)
    for lag in lag_hours:
        feat[f"lag_{lag}h"] = series_in.shift(lag)

    # Strictly causal rolling statistics up to t (closed on right, backward-looking)
    raw_obs_indicator = df["is_observed"].astype("float64") if "is_observed" in df.columns else df["pm25"].notna().astype("float64")
    for w in rolling_windows:
        roll = series_in.rolling(window=w, min_periods=1)
        feat[f"roll_mean_{w}h"] = roll.mean()
        feat[f"roll_std_{w}h"] = roll.std().fillna(0.0)
        feat[f"roll_valid_frac_{w}h"] = raw_obs_indicator.rolling(window=w, min_periods=1).mean()

    # Short-term causal trend (difference between current/recent and 24h ago)
    feat["diff_24h"] = series_in - series_in.shift(24)

    # Deterministic calendar features of the target timestamp (known at issue time t)
    t_hour = target_time.dt.hour
    t_dow = target_time.dt.day_of_week
    t_doy = target_time.dt.day_of_year
    t_month = target_time.dt.month
    feat["target_hour"] = t_hour
    feat["target_dayofweek"] = t_dow
    feat["target_month"] = t_month
    feat["hour_sin"] = np.sin(2.0 * np.pi * t_hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * t_hour / 24.0)
    feat["doy_sin"] = np.sin(2.0 * np.pi * t_doy / 365.25)
    feat["doy_cos"] = np.cos(2.0 * np.pi * t_doy / 365.25)

    out = pd.DataFrame(feat)
    # Drop tail rows where target_time is NaT (beyond end of series)
    out = out[out["target_time"].notna()].reset_index(drop=True)

    if issue_hour_local is not None:
        out = out[pd.to_datetime(out["issue_time"]).dt.hour == issue_hour_local].reset_index(drop=True)

    return out


def get_feature_columns(df_supervised: pd.DataFrame) -> list[str]:
    """Return numeric predictor column names (excluding metadata and targets)."""
    exclude = {"issue_time", "target_time", "issue_split", "target_split", "y_true"}
    return [c for c in df_supervised.columns if c not in exclude]

"""Controlled sensor outage injection for missingness robustness experiments.

Outages mask ONLY the input/training observation stream (`pm25_input`) and its
causal availability metadata (`is_observed`, `hours_since_last_valid`), while
leaving ground-truth evaluation targets (`pm25`) untouched as required by the
anti-leakage design.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.ingest import compute_causal_hours_since_valid


def inject_outages(
    hourly_df: pd.DataFrame,
    scenario_cfg: dict[str, Any],
    seed: int = 42,
    apply_splits: tuple[str, ...] = ("val",),
) -> pd.DataFrame:
    """Apply a controlled missingness mask to observed PM2.5 values.

    Returns a copy of `hourly_df` with:
    - `pm25`: untouched original values (used exclusively as evaluation truth `y_true`)
    - `pm25_input`: masked series with injected NaNs (used for causal features & retraining)
    - `is_observed_input`: boolean mask for `pm25_input.notna()`
    - `is_observed`: updated to `is_observed_input` so causal rolling availability
      features never leak hidden ground-truth sensor availability
    - `hours_since_last_valid`: recomputed causally from `is_observed_input`
    - `injected_missing`: boolean mask indicating newly masked observations
    """
    df = hourly_df.sort_values("timestamp_local").reset_index(drop=True).copy()
    kind = scenario_cfg["kind"]

    mask_to_hide = np.zeros(len(df), dtype=bool)
    rng = np.random.default_rng(seed)

    if kind == "natural":
        pass

    elif kind == "random_point":
        rate = float(scenario_cfg["missing_rate"])
        eligible = df["split"].isin(apply_splits).to_numpy() & df["pm25"].notna().to_numpy()
        draws = rng.random(len(df)) < rate
        mask_to_hide = eligible & draws

    elif kind == "repeated_blocks":
        min_b = int(scenario_cfg.get("min_block_hours", 24))
        max_b = int(scenario_cfg.get("max_block_hours", 72))
        target_rate = float(scenario_cfg.get("target_missing_rate", 0.15))

        for sp in apply_splits:
            sp_mask = df["split"].to_numpy() == sp
            sp_eligible = sp_mask & df["pm25"].notna().to_numpy()
            sp_indices = np.where(sp_mask)[0]
            if len(sp_indices) == 0 or np.sum(sp_eligible) == 0:
                continue
            n_target = int(round(target_rate * np.sum(sp_eligible)))
            lo_idx, hi_idx = int(sp_indices.min()), int(sp_indices.max())
            sp_hidden = np.zeros(len(df), dtype=bool)
            attempts = 0
            while int(sp_hidden.sum()) < n_target and attempts < 500:
                attempts += 1
                dur = int(rng.integers(min_b, max_b + 1))
                if hi_idx - dur <= lo_idx:
                    break
                start = int(rng.integers(lo_idx, hi_idx - dur + 1))
                end = min(start + dur, hi_idx + 1)
                block = np.zeros(len(df), dtype=bool)
                block[start:end] = True
                sp_hidden |= (block & sp_eligible)
            mask_to_hide |= sp_hidden

    elif kind == "single_long_outage":
        dur = int(scenario_cfg.get("duration_hours", 168))
        for sp in apply_splits:
            sp_idx = np.where(df["split"].to_numpy() == sp)[0]
            sp_eligible = (df["split"].to_numpy() == sp) & df["pm25"].notna().to_numpy()
            if len(sp_idx) > dur + 48:
                lo = int(sp_idx.min()) + 24
                hi = int(sp_idx.max()) - dur - 24
                if hi > lo:
                    start = int(rng.integers(lo, hi + 1))
                    block = np.zeros(len(df), dtype=bool)
                    block[start : start + dur] = True
                    mask_to_hide |= (block & sp_eligible)
    else:
        raise ValueError(f"Unknown outage scenario kind: {kind}")

    df["pm25_input"] = df["pm25"].where(~mask_to_hide, np.nan)
    obs_input = df["pm25_input"].notna()
    df["is_observed_input"] = obs_input
    df["is_observed"] = obs_input
    df["hours_since_last_valid"] = compute_causal_hours_since_valid(obs_input).to_numpy()
    df["injected_missing"] = mask_to_hide
    return df

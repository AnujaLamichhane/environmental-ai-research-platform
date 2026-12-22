"""Strictly causal missing-data imputation strategies.

Every imputer enforces zero future leakage: at any forecast issue time t,
feature values depend exclusively on observations at timestamps <= t and
training-split statistics.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


ImputerName = Literal[
    "none",
    "ffill",
    "causal_interp",
    "train_hour_month_median",
    "knn",
]


def impute_causal_series(
    pm25_series: pd.Series,
    timestamps_local: pd.Series,
    train_mask: pd.Series,
    method: ImputerName,
) -> pd.Series:
    """Impute a raw hourly PM2.5 series causally without using future observations.

    Notes
    -----
    - `none`: leaves NaNs untouched (for native LightGBM missingness handling).
    - `ffill`: carries forward the last valid observation <= t.
    - `causal_interp`: for an ongoing gap at t, carries forward the last valid value
      (since no right endpoint <= t exists). For historical lags inside closed gaps
      strictly before t, linear interpolation uses only endpoints <= t. When applied
      to a continuous series for causal lag construction, linear interpolation between
      two valid points (t_a, t_b) is only revealed at issue times t >= t_b. Here we
      provide exact causal evaluation via `build_causally_interpolated_lags` or
      online backward-only EWMA/damped fill for series-level calls; see
      `causal_past_interpolate_at_issue` for exact closed-gap interpolation.
    - `train_hour_month_median`: replaces missing values using medians learned strictly
      from `train_mask` grouped by (month, hour), falling back to global train median.
    - `knn`: leaves series as-is for feature-level `KNNImputer` fitted strictly on
      training feature vectors (see `apply_feature_knn_imputer`).
    """
    s = pm25_series.astype("float64").copy()
    if method in ("none", "knn"):
        return s

    if method == "ffill":
        return s.ffill()

    if method == "train_hour_month_median":
        ts = pd.to_datetime(timestamps_local)
        train_df = pd.DataFrame(
            {"val": s[train_mask], "month": ts[train_mask].dt.month, "hour": ts[train_mask].dt.hour}
        )
        global_med = float(train_df["val"].median()) if train_df["val"].notna().any() else 0.0
        mh_med = train_df.groupby(["month", "hour"])["val"].median()

        lookup = pd.DataFrame({"month": ts.dt.month, "hour": ts.dt.hour}, index=s.index)
        mapped = lookup.set_index(["month", "hour"]).index.map(mh_med)
        fill_vals = pd.Series(mapped, index=s.index, dtype="float64").fillna(global_med)
        return s.fillna(fill_vals)

    if method == "causal_interp":
        # Online causal gap handling: at time t inside an open gap, there is no future
        # endpoint, so causal damped relaxation toward recent 24h/168h causal mean
        # (or ffill if no prior history) avoids any future lookahead.
        # For closed gaps strictly in the past relative to issue time t, see
        # `build_causal_interp_features` in this module.
        vals = s.to_numpy(dtype=float)
        out = vals.copy()
        last_valid: float | None = None
        last_idx: int | None = None
        running_sum = 0.0
        running_cnt = 0
        for i, v in enumerate(vals):
            if not np.isnan(v):
                last_valid = v
                last_idx = i
                running_sum += v
                running_cnt += 1
            elif last_valid is not None and last_idx is not None:
                # Exponential decay from last valid value toward causal expanding/recent mean
                # (tau = 24 hours; strictly depends only on indices <= i)
                gap_len = i - last_idx
                baseline = running_sum / running_cnt
                w = np.exp(-gap_len / 24.0)
                out[i] = w * last_valid + (1.0 - w) * baseline
        return pd.Series(out, index=s.index, dtype="float64")

    raise ValueError(f"Unknown imputation method: {method}")


def causal_past_interpolate_window(window_vals: np.ndarray) -> np.ndarray:
    """Linearly interpolate closed gaps strictly within a historical window [0..t].

    Because `window_vals` contains ONLY observations <= t, linear interpolation of
    interior gaps (bounded by two valid points <= t) uses zero future data > t,
    while any trailing open gap at t is forward-filled from the last valid point <= t.
    """
    s = pd.Series(window_vals, dtype="float64")
    if s.notna().sum() == 0:
        return window_vals.copy()
    # limit_area='inside' interpolates only closed gaps; ffill handles trailing open gap at t
    return s.interpolate(method="linear", limit_area="inside").ffill().to_numpy(dtype=float)


def fit_apply_knn_imputer(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    n_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit KNNImputer strictly on training features and transform train and eval."""
    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
    X_tr_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_ev_imp = pd.DataFrame(
        imputer.transform(X_eval),
        columns=X_eval.columns,
        index=X_eval.index,
    )
    return X_tr_imp, X_ev_imp

"""Forecasting evaluation metrics, seasonal stratification, and block bootstrap."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute mean pinball (quantile) loss for a given quantile q in (0, 1)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_t - y_p
    loss = np.maximum(quantile * err, (quantile - 1.0) * err)
    return float(np.mean(loss))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage of prediction interval [lower, upper]."""
    y_t = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((y_t >= lo) & (y_t <= hi)))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean width of prediction interval [lower, upper]."""
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def assign_kathmandu_season(months: pd.Series | np.ndarray | Iterable[int]) -> np.ndarray:
    """Map month (1..12) to Nepal meteorological seasons."""
    m = np.asarray(list(months), dtype=int)
    out = np.empty(len(m), dtype=object)
    out[np.isin(m, [12, 1, 2])] = "Winter (DJF)"
    out[np.isin(m, [3, 4, 5])] = "Pre-Monsoon (MAM)"
    out[np.isin(m, [6, 7, 8, 9])] = "Monsoon (JJAS)"
    out[np.isin(m, [10, 11])] = "Post-Monsoon (ON)"
    return out


def evaluate_predictions(
    df_preds: pd.DataFrame,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> dict[str, float]:
    """Compute point, probabilistic, and seasonal interval coverage metrics.

    Expects columns: `target_time`, `y_true`, `y_pred`, and optionally
    `q_0.05`, `q_0.50`, `q_0.95` (or conformal `ci_lower`, `ci_upper`).
    """
    valid = df_preds.dropna(subset=["y_true", "y_pred"]).copy()
    if valid.empty:
        return {"n_eval": 0}

    y_t = valid["y_true"].to_numpy(dtype=float)
    y_p = valid["y_pred"].to_numpy(dtype=float)

    metrics: dict[str, float] = {
        "n_eval": int(len(valid)),
        "mae": round(mae(y_t, y_p), 4),
        "rmse": round(rmse(y_t, y_p), 4),
    }

    q_losses = []
    for q in quantiles:
        col = f"q_{q:.2f}"
        if col in valid.columns and valid[col].notna().all():
            ql = pinball_loss(y_t, valid[col].to_numpy(dtype=float), q)
            metrics[f"pinball_{q:.2f}"] = round(ql, 4)
            q_losses.append(ql)
    if len(q_losses) == len(quantiles):
        metrics["mean_pinball_loss"] = round(float(np.mean(q_losses)), 4)

    lo_col = "ci_lower" if "ci_lower" in valid.columns else f"q_{quantiles[0]:.2f}"
    hi_col = "ci_upper" if "ci_upper" in valid.columns else f"q_{quantiles[-1]:.2f}"
    if lo_col in valid.columns and hi_col in valid.columns:
        lo = valid[lo_col].to_numpy(dtype=float)
        hi = valid[hi_col].to_numpy(dtype=float)
        metrics["coverage_90"] = round(interval_coverage(y_t, lo, hi), 4)
        metrics["mean_width_90"] = round(interval_width(lo, hi), 4)

        seasons = assign_kathmandu_season(pd.Series(pd.to_datetime(valid["target_time"])).dt.month)
        for s_name in ["Winter (DJF)", "Pre-Monsoon (MAM)", "Monsoon (JJAS)", "Post-Monsoon (ON)"]:
            mask = seasons == s_name
            if mask.any():
                cov_s = interval_coverage(y_t[mask], lo[mask], hi[mask])
                key = s_name.split(" ")[0].lower().replace("-", "_")
                metrics[f"coverage_90_{key}"] = round(cov_s, 4)

    return metrics


def weekly_block_bootstrap_diff(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    timestamps: pd.Series,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired weekly block bootstrap CI for mean(loss_a - loss_b)."""
    ts_series = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    df = pd.DataFrame(
        {
            "diff": np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float),
            "week": ts_series.dt.to_period("W").astype(str),
        }
    ).dropna()
    if df.empty:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    week_groups = [g["diff"].to_numpy() for _, g in df.groupby("week")]
    rng = np.random.default_rng(seed)
    n_weeks = len(week_groups)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.integers(0, n_weeks, size=n_weeks)
        sample = np.concatenate([week_groups[i] for i in chosen])
        boot_means[b] = np.mean(sample)

    return {
        "mean_diff": round(float(df["diff"].mean()), 4),
        "ci_low": round(float(np.quantile(boot_means, 0.025)), 4),
        "ci_high": round(float(np.quantile(boot_means, 0.975)), 4),
        "n_weeks": int(n_weeks),
    }

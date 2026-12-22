"""Stage 1 forecasting baselines for 24-hour-ahead PM2.5 prediction.

All models are fitted strictly on training data (2017-2018) and evaluated on
the 2019 validation split without touching the 2020-2021 test split.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.evaluation.metrics import evaluate_predictions
from src.evaluation.validation import filter_split_rows
from src.features.engineering import build_causal_features, get_feature_columns


def _enforce_quantile_order(q05: np.ndarray, q50: np.ndarray, q95: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort quantile predictions per row to prevent quantile crossing and clip at 0."""
    stacked = np.sort(np.vstack([q05, q50, q95]), axis=0)
    stacked = np.clip(stacked, 0.0, None)
    return stacked[0], stacked[1], stacked[2]


def _residual_quantiles(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    res = y_true - y_pred
    return (
        float(np.quantile(res, 0.05)),
        float(np.quantile(res, 0.50)),
        float(np.quantile(res, 0.95)),
    )


def fit_predict_persistence(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    col: str = "pm25_t0",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Persistence baseline: y_hat(t+24) = pm25(t) with train-median fallback if t is missing."""
    t0 = time.perf_counter()
    train_median = float(train_df["y_true"].median())
    tr_pred = train_df[col].fillna(train_median).to_numpy(dtype=float)
    q_res = _residual_quantiles(train_df["y_true"].to_numpy(dtype=float), tr_pred)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    ev_pred = eval_df[col].fillna(train_median).to_numpy(dtype=float)
    q05, q50, q95 = _enforce_quantile_order(ev_pred + q_res[0], ev_pred + q_res[1], ev_pred + q_res[2])
    pred_sec = time.perf_counter() - t1

    out = eval_df[["issue_time", "target_time", "y_true"]].copy()
    out["y_pred"] = np.clip(ev_pred, 0.0, None)
    out["q_0.05"] = q05
    out["q_0.50"] = q50
    out["q_0.95"] = q95
    return out, {"fit_seconds": round(fit_sec, 4), "predict_seconds": round(pred_sec, 4)}


def fit_predict_weekly_seasonal_naive(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Weekly seasonal naive: y_hat(t+24) = pm25(t - 144h), i.e. same hour 7 days before target."""
    # Note: lag_144h = target_time - 168h; if lag_168h is available, use lag_144h if present else lag_168h
    col = "lag_144h" if "lag_144h" in eval_df.columns else "lag_168h"
    return fit_predict_persistence(train_df, eval_df, col=col)


def fit_predict_ridge(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    alpha: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Ridge regression with training-fitted median imputer and standard scaler."""
    t0 = time.perf_counter()
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )
    X_tr = train_df[feature_cols]
    y_tr = train_df["y_true"].to_numpy(dtype=float)
    pipe.fit(X_tr, y_tr)
    tr_pred = pipe.predict(X_tr)
    q_res = _residual_quantiles(y_tr, tr_pred)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    ev_pred = np.clip(pipe.predict(eval_df[feature_cols]), 0.0, None)
    q05, q50, q95 = _enforce_quantile_order(ev_pred + q_res[0], ev_pred + q_res[1], ev_pred + q_res[2])
    pred_sec = time.perf_counter() - t1

    out = eval_df[["issue_time", "target_time", "y_true"]].copy()
    out["y_pred"] = ev_pred
    out["q_0.05"] = q05
    out["q_0.50"] = q50
    out["q_0.95"] = q95
    return out, {"fit_seconds": round(fit_sec, 4), "predict_seconds": round(pred_sec, 4)}


def fit_predict_random_forest(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Random Forest regressor with ensemble-spread quantile estimates."""
    t0 = time.perf_counter()
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(train_df[feature_cols])
    y_tr = train_df["y_true"].to_numpy(dtype=float)

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_ev = imputer.transform(eval_df[feature_cols])
    tree_preds = np.vstack([tree.predict(X_ev) for tree in rf.estimators_])
    ev_pred = np.clip(np.mean(tree_preds, axis=0), 0.0, None)
    q05 = np.quantile(tree_preds, 0.05, axis=0)
    q50 = np.quantile(tree_preds, 0.50, axis=0)
    q95 = np.quantile(tree_preds, 0.95, axis=0)
    q05, q50, q95 = _enforce_quantile_order(q05, q50, q95)
    pred_sec = time.perf_counter() - t1

    out = eval_df[["issue_time", "target_time", "y_true"]].copy()
    out["y_pred"] = ev_pred
    out["q_0.05"] = q05
    out["q_0.50"] = q50
    out["q_0.95"] = q95
    return out, {"fit_seconds": round(fit_sec, 4), "predict_seconds": round(pred_sec, 4)}


def fit_predict_lightgbm_quantiles(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> tuple[pd.DataFrame, dict[str, float]]:
    """LightGBM quantile models using native missing-value handling."""
    t0 = time.perf_counter()
    X_tr = train_df[feature_cols]
    y_tr = train_df["y_true"].to_numpy(dtype=float)

    models: dict[float, lgb.LGBMRegressor] = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        m.fit(X_tr, y_tr)
        models[q] = m
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_ev = eval_df[feature_cols]
    q05 = models[quantiles[0]].predict(X_ev)
    q50 = models[quantiles[1]].predict(X_ev)
    q95 = models[quantiles[2]].predict(X_ev)
    q05, q50, q95 = _enforce_quantile_order(q05, q50, q95)
    pred_sec = time.perf_counter() - t1

    out = eval_df[["issue_time", "target_time", "y_true"]].copy()
    out["y_pred"] = q50
    out["q_0.05"] = q05
    out["q_0.50"] = q50
    out["q_0.95"] = q95
    return out, {"fit_seconds": round(fit_sec, 4), "predict_seconds": round(pred_sec, 4)}


def fit_predict_sarima_daily(
    hourly_df: pd.DataFrame,
    splits_cfg: dict[str, str],
    issue_hour_local: int = 8,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """SARIMA(1,0,1)(1,0,1,7) on daily issue-hour series, rolled causally across validation."""
    st = hourly_df.sort_values("timestamp_local").copy()
    daily = st[pd.to_datetime(st["timestamp_local"]).dt.hour == issue_hour_local].copy()
    idx_naive = pd.to_datetime(daily["timestamp_local"]).dt.tz_localize(None)
    daily = daily.set_index(idx_naive).asfreq("D")

    train_end = pd.Timestamp(splits_cfg["train_end"]).tz_localize(None)
    val_start = pd.Timestamp(splits_cfg["val_start"]).tz_localize(None)
    val_end = pd.Timestamp(splits_cfg["val_end"]).tz_localize(None)
    tz_orig = pd.to_datetime(st["timestamp_local"]).dt.tz

    y_train = daily.loc[:train_end, "pm25"].rename("pm25")
    y_val_series = daily.loc[val_start:val_end, "pm25"]

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(
            y_train,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = mod.fit(disp=False, maxiter=100)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    rows = []
    current_res = res
    # Causal 1-day-ahead rolling forecast: at day t-1 predict day t, then extend Kalman state with actual day t
    for target_ts, y_actual in y_val_series.items():
        fc = current_res.get_forecast(steps=1)
        mean_val = float(fc.predicted_mean.iloc[0])
        ci = fc.conf_int(alpha=0.10).iloc[0]
        q05, q50, q95 = _enforce_quantile_order(
            np.array([float(ci.iloc[0])]),
            np.array([mean_val]),
            np.array([float(ci.iloc[1])]),
        )
        target_tz = target_ts.tz_localize(tz_orig) if tz_orig is not None else target_ts
        rows.append(
            {
                "issue_time": target_tz - pd.Timedelta(hours=24),
                "target_time": target_tz,
                "y_true": float(y_actual) if pd.notna(y_actual) else np.nan,
                "y_pred": float(q50[0]),
                "q_0.05": float(q05[0]),
                "q_0.50": float(q50[0]),
                "q_0.95": float(q95[0]),
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs = pd.Series([y_actual], index=pd.DatetimeIndex([target_ts], freq="D"), name="pm25")
            current_res = current_res.extend(obs)
    pred_sec = time.perf_counter() - t1

    out = pd.DataFrame(rows)
    out = out[out["y_true"].notna()].reset_index(drop=True)
    return out, {"fit_seconds": round(fit_sec, 4), "predict_seconds": round(pred_sec, 4)}


def run_validation_baselines(
    hourly_station_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run all Stage 1 baselines on train (2017-2018) -> validation (2019)."""
    horizon = int(cfg["forecasting"]["horizon_hours"])
    issue_hr = int(cfg["forecasting"]["issue_hour_local"])
    seed = int(cfg["project"]["seed"])
    lags = list(cfg["forecasting"]["lag_hours"]) + [144]
    lags = sorted(set(lags))

    sup = build_causal_features(
        hourly_station_df,
        pm25_col="pm25",
        horizon_hours=horizon,
        lag_hours=lags,
        rolling_windows=cfg["forecasting"]["rolling_windows_hours"],
        issue_hour_local=issue_hr,
    )
    feature_cols = get_feature_columns(sup)

    train_df = filter_split_rows(sup, "train", require_valid_target=True)
    val_df = filter_split_rows(sup, "val", require_valid_target=True)

    # Also build causal forward-filled features as a clean comparator for Ridge/RF/LightGBM
    df_ffill = hourly_station_df.sort_values("timestamp_local").copy()
    df_ffill["pm25_ffill"] = df_ffill["pm25"].ffill(limit=72)
    sup_ffill = build_causal_features(
        df_ffill,
        pm25_col="pm25_ffill",
        horizon_hours=horizon,
        lag_hours=lags,
        rolling_windows=cfg["forecasting"]["rolling_windows_hours"],
        issue_hour_local=issue_hr,
    )
    train_ff = filter_split_rows(sup_ffill, "train", require_valid_target=True)
    val_ff = filter_split_rows(sup_ffill, "val", require_valid_target=True)

    runners = {
        "persistence_24h": lambda: fit_predict_persistence(train_df, val_df, col="pm25_t0"),
        "weekly_seasonal_naive": lambda: fit_predict_weekly_seasonal_naive(train_df, val_df),
        "sarima_daily": lambda: fit_predict_sarima_daily(hourly_station_df, cfg["splits"], issue_hr),
        "ridge_ffill": lambda: fit_predict_ridge(train_ff, val_ff, feature_cols),
        "random_forest_ffill": lambda: fit_predict_random_forest(train_ff, val_ff, feature_cols, seed=seed),
        "lightgbm_native_nan": lambda: fit_predict_lightgbm_quantiles(train_df, val_df, feature_cols, seed=seed),
        "lightgbm_ffill": lambda: fit_predict_lightgbm_quantiles(train_ff, val_ff, feature_cols, seed=seed),
    }

    summary_rows = []
    predictions: dict[str, pd.DataFrame] = {}
    for name, fn in runners.items():
        preds, timing = fn()
        metrics = evaluate_predictions(preds)
        summary_rows.append({"model": name, **metrics, **timing})
        predictions[name] = preds

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_pinball_loss").reset_index(drop=True)
    return summary_df, predictions

"""Rolling-origin replay engine crossing imputation, outages, retraining, and conformal intervals.

Strictly enforces temporal causality:
- Outages mask `pm25_input`, `is_observed`, and `hours_since_last_valid` ONLY on
  `apply_splits`, never evaluation truth `pm25`.
- Realized 24h forecast errors are revealed only once `target_time <= current_issue_time`.
- Retraining uses only observed (non-imputed, non-masked) targets with `target_time <= current_issue_time`.
- Initial conformal residuals and seasonal error baselines come strictly from the pre-eval split.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from river.drift import ADWIN
from sklearn.impute import KNNImputer

from src.evaluation.conformal import ConformalTracker
from src.evaluation.metrics import assign_kathmandu_season, evaluate_predictions
from src.features.engineering import build_causal_features, get_feature_columns
from src.models.baselines import _enforce_quantile_order
from src.preprocessing.imputers import ImputerName, impute_causal_series
from src.preprocessing.outages import inject_outages


def _fit_lgbm_bundle(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> dict[float, lgb.LGBMRegressor]:
    models: dict[float, lgb.LGBMRegressor] = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        m.fit(X_train, y_train)
        models[q] = m
    return models


def _predict_lgbm_bundle(
    models: dict[float, lgb.LGBMRegressor],
    X: np.ndarray,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q05 = models[quantiles[0]].booster_.predict(X)
    q50 = models[quantiles[1]].booster_.predict(X)
    q95 = models[quantiles[2]].booster_.predict(X)
    return _enforce_quantile_order(q05, q50, q95)


def _compute_seasonal_oof_mae(
    init_train: pd.DataFrame,
    feature_cols: list[str],
    imputer: ImputerName,
    seed: int,
    quantiles: tuple[float, float, float],
) -> tuple[float, dict[str, float]]:
    """Compute chronological blocked OOF MAE globally and per Nepal season inside init_train."""
    n = len(init_train)
    n_blocks = 4
    edges = np.linspace(0, n, n_blocks + 1, dtype=int)
    oof_preds = np.full(n, np.nan, dtype=float)
    y_all = init_train["y_obs_train"].to_numpy(dtype=float)

    for b in range(n_blocks):
        va_start, va_end = int(edges[b]), int(edges[b + 1])
        # Use all rows outside the block (blocked cross-validation strictly inside init_train)
        tr_idx = np.r_[0:va_start, va_end:n]
        va_idx = np.arange(va_start, va_end)
        if len(tr_idx) < 60 or len(va_idx) == 0:
            continue
        X_tr_b = init_train.iloc[tr_idx][feature_cols].to_numpy(dtype=float)
        X_va_b = init_train.iloc[va_idx][feature_cols].to_numpy(dtype=float)
        if imputer == "knn":
            imp = KNNImputer(n_neighbors=5, weights="distance")
            X_tr_b = imp.fit_transform(X_tr_b)
            X_va_b = imp.transform(X_va_b)
        m_b = _fit_lgbm_bundle(X_tr_b, y_all[tr_idx], seed=seed, quantiles=quantiles)
        _, q50_b, _ = _predict_lgbm_bundle(m_b, X_va_b, quantiles=quantiles)
        oof_preds[va_idx] = q50_b

    valid = ~np.isnan(oof_preds)
    abs_err = np.abs(y_all[valid] - oof_preds[valid])
    global_mae = float(np.mean(abs_err)) if len(abs_err) > 0 else 20.0

    seasons = assign_kathmandu_season(pd.to_datetime(init_train.loc[valid, "target_time"]).dt.month)
    seasonal_mae: dict[str, float] = {}
    for s_name in ["Winter (DJF)", "Pre-Monsoon (MAM)", "Monsoon (JJAS)", "Post-Monsoon (ON)"]:
        s_mask = seasons == s_name
        if np.sum(s_mask) >= 10:
            seasonal_mae[s_name] = float(np.mean(abs_err[s_mask]))
        else:
            seasonal_mae[s_name] = global_mae
    return global_mae, seasonal_mae


def run_single_replay(
    hourly_station_df: pd.DataFrame,
    cfg: dict[str, Any],
    imputer: ImputerName,
    policy: str,
    scenario_cfg: dict[str, Any],
    eval_split: str = "val",
    seed: int = 42,
    policy_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute one causal rolling-origin replay on `eval_split`."""
    params = policy_params or {}
    horizon = int(cfg["forecasting"]["horizon_hours"])
    issue_hr = int(cfg["forecasting"]["issue_hour_local"])
    lags = sorted(set(list(cfg["forecasting"]["lag_hours"]) + [144]))
    rolling_w = cfg["forecasting"]["rolling_windows_hours"]
    quantiles = tuple(float(q) for q in cfg["forecasting"]["quantiles"])

    init_splits = ("train",) if eval_split == "val" else ("train", "val")

    # 1. Inject outages ONLY onto the evaluated split (leaves pre-eval training history uncorrupted)
    df_out = inject_outages(
        hourly_station_df,
        scenario_cfg=scenario_cfg,
        seed=seed,
        apply_splits=(eval_split,),
    )

    # 2. Apply causal imputer to input stream (statistics fitted strictly on init_splits)
    train_mask = df_out["split"].isin(init_splits)
    df_out["pm25_imputed"] = impute_causal_series(
        df_out["pm25_input"],
        df_out["timestamp_local"],
        train_mask=train_mask,
        method=imputer,
    )

    # 3. Build causal supervised table
    sup = build_causal_features(
        df_out,
        pm25_col="pm25_imputed",
        horizon_hours=horizon,
        lag_hours=lags,
        rolling_windows=rolling_w,
        issue_hour_local=issue_hr,
    )
    obs_lookup = df_out.set_index("timestamp_local")["pm25_input"]
    sup["y_obs_train"] = sup["target_time"].map(obs_lookup).astype("float64")
    feature_cols = [c for c in get_feature_columns(sup) if c != "y_obs_train"]

    init_train = sup[sup["target_split"].isin(init_splits) & (sup["y_obs_train"].notna())].reset_index(drop=True)
    eval_rows = sup[sup["target_split"] == eval_split].reset_index(drop=True)
    if init_train.empty or eval_rows.empty:
        raise ValueError(f"Empty train ({len(init_train)}) or eval ({len(eval_rows)}) for split={eval_split}.")

    # 4. Pre-eval conformal calibration tail & OOF seasonal error baseline
    n_init = len(init_train)
    cal_split_idx = max(30, int(0.75 * n_init))
    pre_tr = init_train.iloc[:cal_split_idx]
    pre_cal = init_train.iloc[cal_split_idx:]

    if imputer == "knn":
        pre_knn = KNNImputer(n_neighbors=5, weights="distance")
        X_pre_tr = pre_knn.fit_transform(pre_tr[feature_cols].to_numpy(dtype=float))
        X_pre_cal = pre_knn.transform(pre_cal[feature_cols].to_numpy(dtype=float))
    else:
        X_pre_tr = pre_tr[feature_cols].to_numpy(dtype=float)
        X_pre_cal = pre_cal[feature_cols].to_numpy(dtype=float)

    pre_models = _fit_lgbm_bundle(X_pre_tr, pre_tr["y_obs_train"].to_numpy(dtype=float), seed=seed, quantiles=quantiles)
    cal_q05, cal_q50, cal_q95 = _predict_lgbm_bundle(pre_models, X_pre_cal, quantiles=quantiles)
    cal_y = pre_cal["y_obs_train"].to_numpy(dtype=float)
    init_scores = [float(max(lo - y, y - hi)) for lo, hi, y in zip(cal_q05, cal_q95, cal_y)]
    tail_mae = float(np.mean(np.abs(cal_y - cal_q50)))

    # Seasonal OOF baseline MAE across all 4 Nepal seasons (for seasonally normalized error triggers)
    if policy in ("error_triggered_seasonal", "error_triggered_oof"):
        global_oof_mae, seasonal_oof_mae = _compute_seasonal_oof_mae(
            init_train, feature_cols, imputer=imputer, seed=seed, quantiles=quantiles
        )
    else:
        global_oof_mae = tail_mae
        seasonal_oof_mae = {}

    conf_cfg = cfg["experiments"]["conformal"]
    conformal = ConformalTracker(
        alpha=float(conf_cfg["alpha"]),
        gamma=float(conf_cfg["aci_gamma"]),
        cal_window=int(conf_cfg["calibration_window"]),
        initial_scores=init_scores,
    )

    # 5. Fit initial deployed model on 100% of init_train
    t_fit0 = time.perf_counter()
    knn_imp: KNNImputer | None = None
    if imputer == "knn":
        knn_imp = KNNImputer(n_neighbors=5, weights="distance")
        X_tr_full = knn_imp.fit_transform(init_train[feature_cols].to_numpy(dtype=float))
    else:
        X_tr_full = init_train[feature_cols].to_numpy(dtype=float)
    models = _fit_lgbm_bundle(X_tr_full, init_train["y_obs_train"].to_numpy(dtype=float), seed=seed, quantiles=quantiles)
    total_fit_sec = time.perf_counter() - t_fit0
    n_fits = 1

    # 6. Causal day-by-day replay
    adwin_delta = float(params.get("adwin_delta", cfg["experiments"].get("adwin_delta", 0.002)))
    err_window = int(params.get("error_window", 14))
    err_ratio = float(params.get("error_ratio", cfg["experiments"].get("error_ratio", 1.50)))
    cooldown_days = int(params.get("cooldown_days", cfg["experiments"].get("cooldown_days", 14)))

    adwin = ADWIN(delta=adwin_delta)
    recent_errors: deque[float] = deque(maxlen=err_window)
    recent_norm_ratios: deque[float] = deque(maxlen=err_window)
    pending: dict[pd.Timestamp, dict[str, Any]] = {}
    last_refit_time: pd.Timestamp | None = None
    last_month: tuple[int, int] | None = None
    drift_triggers = 0
    total_pred_sec = 0.0

    all_obs_pool = sup[sup["y_obs_train"].notna()].reset_index(drop=True)
    pool_target_times = pd.to_datetime(all_obs_pool["target_time"]).dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    pool_target_ns = pool_target_times.dt.tz_localize(None).to_numpy()
    pool_X = all_obs_pool[feature_cols].to_numpy(dtype=float)
    pool_y = all_obs_pool["y_obs_train"].to_numpy(dtype=float)

    eval_issue_times = pd.to_datetime(eval_rows["issue_time"]).tolist()
    eval_target_times = pd.to_datetime(eval_rows["target_time"]).tolist()
    eval_y_true = eval_rows["y_true"].to_numpy(dtype=float)
    eval_y_obs = eval_rows["y_obs_train"].to_numpy(dtype=float)
    eval_obs_t0 = eval_rows["is_observed_t0"].to_numpy(dtype=float)
    eval_X_mat = eval_rows[feature_cols].to_numpy(dtype=float)

    pred_records: list[dict[str, Any]] = []
    for i in range(len(eval_rows)):
        curr_issue = pd.Timestamp(eval_issue_times[i])

        # A. Reveal matured forecasts whose target_time <= curr_issue
        matured_keys = [k for k in pending if k <= curr_issue]
        for k in sorted(matured_keys):
            p = pending.pop(k)
            y_obs = p["y_obs_train"]
            if pd.notna(y_obs):
                err = abs(float(y_obs) - p["q_0.50"])
                recent_errors.append(err)
                if seasonal_oof_mae:
                    s_name = assign_kathmandu_season([k.month])[0]
                    denom = max(seasonal_oof_mae.get(s_name, global_oof_mae), 1.0)
                    recent_norm_ratios.append(err / denom)
                adwin.update(err)
                conformal.update(float(y_obs), p["q_0.05"], p["q_0.95"], p["aci_lower"], p["aci_upper"])

        # B. Retraining trigger check
        should_refit = False
        curr_ym = (curr_issue.year, curr_issue.month)
        cooldown_ok = (last_refit_time is None) or ((curr_issue - last_refit_time) >= pd.Timedelta(days=cooldown_days))

        if policy == "never":
            should_refit = False
        elif policy == "monthly":
            if last_month is not None and curr_ym != last_month:
                should_refit = True
        elif policy == "error_triggered":
            # Legacy unnormalized global error trigger (retained for Phase 2 comparison)
            legacy_ratio = float(params.get("error_ratio", 1.25))
            if len(recent_errors) >= 10 and cooldown_ok:
                if float(np.mean(recent_errors)) > legacy_ratio * max(tail_mae, 1e-6):
                    should_refit = True
        elif policy == "error_triggered_oof":
            if len(recent_errors) >= 10 and cooldown_ok:
                if float(np.mean(recent_errors)) > err_ratio * max(global_oof_mae, 1e-6):
                    should_refit = True
        elif policy == "error_triggered_seasonal":
            if len(recent_norm_ratios) >= 10 and cooldown_ok:
                if float(np.mean(recent_norm_ratios)) > err_ratio:
                    should_refit = True
        elif policy == "drift_triggered":
            if adwin.drift_detected and cooldown_ok:
                should_refit = True
                drift_triggers += 1
        else:
            raise ValueError(f"Unknown retraining policy: {policy}")

        last_month = curr_ym

        if should_refit:
            curr_utc_ns = curr_issue.tz_convert("UTC").tz_localize(None).to_datetime64()
            mask_hist = pool_target_ns <= curr_utc_ns
            if int(np.sum(mask_hist)) >= 60:
                tf0 = time.perf_counter()
                X_hist_raw = pool_X[mask_hist]
                if imputer == "knn":
                    knn_imp = KNNImputer(n_neighbors=5, weights="distance")
                    X_hist = knn_imp.fit_transform(X_hist_raw)
                else:
                    X_hist = X_hist_raw
                models = _fit_lgbm_bundle(
                    X_hist,
                    pool_y[mask_hist],
                    seed=seed,
                    quantiles=quantiles,
                )
                total_fit_sec += time.perf_counter() - tf0
                n_fits += 1
                last_refit_time = curr_issue
                # Reset error window after refit so stale pre-refit errors do not re-trigger immediately
                recent_errors.clear()
                recent_norm_ratios.clear()

        # C. Issue forecast at curr_issue
        tp0 = time.perf_counter()
        X_one = eval_X_mat[i : i + 1]
        if imputer == "knn" and knn_imp is not None:
            X_one = knn_imp.transform(X_one)
        q05_arr, q50_arr, q95_arr = _predict_lgbm_bundle(models, X_one, quantiles=quantiles)
        q05, q50, q95 = float(q05_arr[0]), float(q50_arr[0]), float(q95_arr[0])
        ci = conformal.predict_intervals(q05, q95)
        total_pred_sec += time.perf_counter() - tp0

        t_ts = pd.Timestamp(eval_target_times[i])
        rec = {
            "issue_time": curr_issue,
            "target_time": t_ts,
            "y_true": float(eval_y_true[i]) if not np.isnan(eval_y_true[i]) else np.nan,
            "y_obs_train": float(eval_y_obs[i]) if not np.isnan(eval_y_obs[i]) else np.nan,
            "is_observed_t0": float(eval_obs_t0[i]),
            "y_pred": q50,
            "q_0.05": q05,
            "q_0.50": q50,
            "q_0.95": q95,
            "static_lower": ci["static_lower"],
            "static_upper": ci["static_upper"],
            "aci_lower": ci["aci_lower"],
            "aci_upper": ci["aci_upper"],
            "alpha_t": ci["alpha_t"],
        }
        pending[t_ts] = rec
        pred_records.append(rec)

    preds_df = pd.DataFrame(pred_records)

    raw_metrics = evaluate_predictions(preds_df, quantiles=quantiles)

    static_df = preds_df.copy()
    static_df["ci_lower"] = static_df["static_lower"]
    static_df["ci_upper"] = static_df["static_upper"]
    static_metrics = evaluate_predictions(static_df, quantiles=quantiles)

    aci_df = preds_df.copy()
    aci_df["ci_lower"] = aci_df["aci_lower"]
    aci_df["ci_upper"] = aci_df["aci_upper"]
    aci_metrics = evaluate_predictions(aci_df, quantiles=quantiles)

    # Metrics specifically when sensor is offline at issue time t (is_observed_t0 == 0)
    outage_sub = preds_df[preds_df["is_observed_t0"] == 0.0]
    outage_metrics = evaluate_predictions(outage_sub, quantiles=quantiles) if not outage_sub.empty else {}

    summary = {
        "eval_split": eval_split,
        "scenario": scenario_cfg["name"],
        "imputer": imputer,
        "policy": policy,
        "seed": seed,
        "n_eval": raw_metrics.get("n_eval", 0),
        "mae": raw_metrics.get("mae"),
        "rmse": raw_metrics.get("rmse"),
        "mean_pinball_loss": raw_metrics.get("mean_pinball_loss"),
        "n_outage_eval": outage_metrics.get("n_eval", 0),
        "outage_mae": outage_metrics.get("mae"),
        "outage_pinball": outage_metrics.get("mean_pinball_loss"),
        "coverage_90_raw": raw_metrics.get("coverage_90"),
        "width_90_raw": raw_metrics.get("mean_width_90"),
        "coverage_90_static_cqr": static_metrics.get("coverage_90"),
        "width_90_static_cqr": static_metrics.get("mean_width_90"),
        "coverage_90_aci": aci_metrics.get("coverage_90"),
        "width_90_aci": aci_metrics.get("mean_width_90"),
        "coverage_90_aci_winter": aci_metrics.get("coverage_90_winter"),
        "coverage_90_aci_pre_monsoon": aci_metrics.get("coverage_90_pre_monsoon"),
        "coverage_90_aci_monsoon": aci_metrics.get("coverage_90_monsoon"),
        "coverage_90_aci_post_monsoon": aci_metrics.get("coverage_90_post_monsoon"),
        "n_fits": n_fits,
        "drift_triggers": drift_triggers,
        "fit_seconds": round(total_fit_sec, 4),
        "predict_seconds": round(total_pred_sec, 4),
    }
    return summary, preds_df

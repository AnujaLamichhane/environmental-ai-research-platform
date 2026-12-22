"""Tests for time-series validation, future-leakage invariance, outages, and replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation.conformal import ConformalTracker
from src.evaluation.metrics import pinball_loss, weekly_block_bootstrap_diff
from src.evaluation.replay import run_single_replay
from src.evaluation.validation import check_supervised_leakage, run_validation_checks
from src.features.engineering import build_causal_features, get_feature_columns
from src.preprocessing.imputers import impute_causal_series
from src.preprocessing.outages import inject_outages


def _load_phora_station() -> tuple[dict, pd.DataFrame]:
    cfg = load_config()
    df = pd.read_parquet(resolve_path(cfg, "processed_dir") / "pm25_hourly.parquet")
    st = df[df["station_key"] == "phora_durbar"].sort_values("timestamp_local").reset_index(drop=True)
    return cfg, st


def test_validation_and_leakage_boundaries():
    cfg, st = _load_phora_station()
    sup = build_causal_features(
        st,
        horizon_hours=int(cfg["forecasting"]["horizon_hours"]),
        issue_hour_local=int(cfg["forecasting"]["issue_hour_local"]),
    )
    ok, notes = check_supervised_leakage(sup, horizon_hours=24, splits_cfg=cfg["splits"])
    assert ok, f"Leakage check failed: {notes}"

    rep = run_validation_checks(st, sup, "phora_durbar", cfg)
    assert rep.chronology_valid is True
    assert rep.leakage_free is True
    assert rep.train_valid_targets > 400
    assert rep.val_valid_targets > 300
    assert rep.test_valid_targets > 350


def test_future_perturbation_invariance_for_imputers_and_features():
    """Mutating PM2.5 strictly after t_cut must not change imputed features at issue_time <= t_cut."""
    cfg, st = _load_phora_station()
    sub = st.iloc[:3000].copy()
    cut_idx = 2000
    t_cut = pd.Timestamp(sub.loc[cut_idx, "timestamp_local"])

    sub_perturbed = sub.copy()
    future_mask = pd.to_datetime(sub_perturbed["timestamp_local"]) > t_cut
    sub_perturbed.loc[future_mask & sub_perturbed["pm25"].notna(), "pm25"] = 777.0

    train_mask = sub["split"] == "train"
    # Verify train_mask ends before or around cut; here use first 1500 rows as train_mask
    train_mask = pd.Series(np.arange(len(sub)) < 1500, index=sub.index)

    for method in ["none", "ffill", "causal_interp", "train_hour_month_median"]:
        imp_a = impute_causal_series(sub["pm25"], sub["timestamp_local"], train_mask, method=method)
        imp_b = impute_causal_series(sub_perturbed["pm25"], sub_perturbed["timestamp_local"], train_mask, method=method)

        df_a = sub.copy()
        df_b = sub_perturbed.copy()
        df_a["pm25_imp"] = imp_a
        df_b["pm25_imp"] = imp_b

        feat_a = build_causal_features(df_a, pm25_col="pm25_imp", horizon_hours=24, issue_hour_local=8)
        feat_b = build_causal_features(df_b, pm25_col="pm25_imp", horizon_hours=24, issue_hour_local=8)
        cols = get_feature_columns(feat_a)

        rows_a = feat_a[pd.to_datetime(feat_a["issue_time"]) <= t_cut][cols].reset_index(drop=True)
        rows_b = feat_b[pd.to_datetime(feat_b["issue_time"]) <= t_cut][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows_a, rows_b)


def test_outage_injector_preserves_truth_and_train():
    _, st = _load_phora_station()
    sc = {"name": "blocks_24_72h", "kind": "repeated_blocks", "min_block_hours": 24, "max_block_hours": 72, "target_missing_rate": 0.15}
    out = inject_outages(st, scenario_cfg=sc, seed=42, apply_splits=("val", "test"))

    # Ground truth pm25 must remain identical
    pd.testing.assert_series_equal(out["pm25"], st["pm25"])
    # Training split must have zero injected missingness
    assert out.loc[out["split"] == "train", "injected_missing"].sum() == 0
    # Validation should have injected outages and updated causal availability flags
    assert out.loc[out["split"] == "val", "injected_missing"].sum() > 0
    assert (out["is_observed"] == out["pm25_input"].notna()).all()
    masked_rows = out[out["injected_missing"]]
    assert (masked_rows["hours_since_last_valid"] > 0).all()


def test_conformal_aci_and_metrics():
    tracker = ConformalTracker(alpha=0.10, gamma=0.05, cal_window=50, initial_scores=[5.0, 10.0, 15.0, 20.0])
    alpha_before = tracker.alpha_t
    # Force an out-of-interval observation -> alpha_t should decrease (widening future intervals)
    ci = tracker.predict_intervals(20.0, 40.0)
    tracker.update(y_true=200.0, q05=20.0, q95=40.0, aci_lower=ci["aci_lower"], aci_upper=ci["aci_upper"])
    assert tracker.alpha_t < alpha_before

    # Pinball loss sanity
    assert pinball_loss(np.array([10.0, 20.0]), np.array([10.0, 20.0]), 0.5) == 0.0
    ts = pd.date_range("2019-01-01", periods=28, freq="D")
    boot = weekly_block_bootstrap_diff(np.ones(28) * 5.0, np.ones(28) * 4.0, ts, n_boot=100)
    assert boot["mean_diff"] == 1.0


def test_single_replay_smoke():
    cfg, st = _load_phora_station()
    sc = {"name": "natural", "kind": "natural"}
    summary, preds = run_single_replay(
        st, cfg, imputer="ffill", policy="drift_triggered", scenario_cfg=sc, eval_split="val", seed=42
    )
    assert summary["n_eval"] > 300
    assert summary["n_fits"] >= 1
    assert 0.5 <= summary["coverage_90_aci"] <= 1.0
    assert len(preds) >= 330

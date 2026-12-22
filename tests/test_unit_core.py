"""Pure unit tests (no raw data files required) for CI reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.conformal import ConformalTracker
from src.evaluation.metrics import evaluate_predictions, pinball_loss
from src.evaluation.validation import check_supervised_leakage
from src.features.engineering import build_causal_features
from src.preprocessing.imputers import causal_past_interpolate_window, impute_causal_series
from src.preprocessing.outages import inject_outages


def _make_synthetic_hourly(n_hours: int = 400) -> pd.DataFrame:
    ts = pd.date_range("2018-12-01 00:00:00", periods=n_hours, freq="h", tz="Asia/Kathmandu")
    rng = np.random.default_rng(7)
    pm25 = 40.0 + 15.0 * np.sin(np.arange(n_hours) * 2 * np.pi / 24.0) + rng.normal(0, 3, n_hours)
    pm25 = np.clip(pm25, 1.0, 500.0)
    pm25[50:55] = np.nan
    splits = np.where(np.arange(n_hours) < 250, "train", "val")
    return pd.DataFrame(
        {
            "station_key": "synthetic",
            "timestamp_local": ts,
            "pm25": pm25,
            "is_observed": ~np.isnan(pm25),
            "hours_since_last_valid": 0.0,
            "split": splits,
        }
    )


def test_synthetic_causal_features_and_leakage():
    df = _make_synthetic_hourly(400)
    sup = build_causal_features(df, horizon_hours=24, issue_hour_local=8)
    ok, notes = check_supervised_leakage(sup, horizon_hours=24)
    assert ok, notes
    assert (pd.to_datetime(sup["target_time"]) > pd.to_datetime(sup["issue_time"])).all()


def test_synthetic_imputers_and_outage_mask():
    df = _make_synthetic_hourly(400)
    tr = df["split"] == "train"
    for m in ["none", "ffill", "causal_interp", "train_hour_month_median"]:
        res = impute_causal_series(df["pm25"], df["timestamp_local"], tr, method=m)
        assert len(res) == len(df)
    arr = np.array([10.0, np.nan, 20.0, np.nan])
    interp = causal_past_interpolate_window(arr)
    assert np.allclose(interp, [10.0, 15.0, 20.0, 20.0])

    out = inject_outages(df, {"name": "mcar_10", "kind": "random_point", "missing_rate": 0.1}, seed=1, apply_splits=("val",))
    assert out.loc[out["split"] == "train", "injected_missing"].sum() == 0
    pd.testing.assert_series_equal(out["pm25"], df["pm25"])


def test_synthetic_conformal_and_metrics():
    ct = ConformalTracker(alpha=0.10, gamma=0.05, initial_scores=[2.0, 4.0, 6.0])
    ci = ct.predict_intervals(10.0, 20.0)
    assert ci["aci_lower"] <= 10.0 and ci["aci_upper"] >= 20.0
    df_p = pd.DataFrame(
        {
            "target_time": pd.date_range("2019-01-01", periods=5, freq="D"),
            "y_true": [15.0, 20.0, 25.0, 30.0, 35.0],
            "y_pred": [14.0, 21.0, 24.0, 31.0, 34.0],
            "q_0.05": [10.0, 15.0, 20.0, 25.0, 30.0],
            "q_0.50": [14.0, 21.0, 24.0, 31.0, 34.0],
            "q_0.95": [19.0, 26.0, 29.0, 36.0, 39.0],
        }
    )
    m = evaluate_predictions(df_p)
    assert m["n_eval"] == 5
    assert m["coverage_90"] == 1.0
    assert pinball_loss(np.array([10.0]), np.array([12.0]), 0.5) == 1.0

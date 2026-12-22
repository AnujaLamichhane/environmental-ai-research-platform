"""Run Stage 1 forecasting baselines on 2019 validation (test split untouched)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation.validation import run_validation_checks
from src.features.engineering import build_causal_features
from src.models.baselines import run_validation_baselines


def main() -> int:
    cfg = load_config()
    processed_path = resolve_path(cfg, "processed_dir") / "pm25_hourly.parquet"
    metrics_dir = resolve_path(cfg, "metrics_dir")
    reports_dir = resolve_path(cfg, "reports_dir")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_path)
    station_key = "phora_durbar"
    st_df = df[df["station_key"] == station_key].sort_values("timestamp_local").reset_index(drop=True)

    # Time-series & anti-leakage validation
    sup = build_causal_features(
        st_df,
        horizon_hours=int(cfg["forecasting"]["horizon_hours"]),
        issue_hour_local=int(cfg["forecasting"]["issue_hour_local"]),
    )
    v_rep = run_validation_checks(df, sup, station_key, cfg)
    if not (v_rep.chronology_valid and v_rep.leakage_free):
        raise RuntimeError(f"Validation checks failed: {v_rep.notes}")
    print(
        f"Validation checks PASSED for {station_key}: "
        f"train_valid={v_rep.train_valid_targets}, val_valid={v_rep.val_valid_targets}, "
        f"test_valid={v_rep.test_valid_targets} (test split untouched)"
    )

    summary_df, preds = run_validation_baselines(st_df, cfg)
    out_csv = metrics_dir / "baselines_val_2019_phora_durbar.csv"
    summary_df.to_csv(out_csv, index=False)

    # Also replicate on Embassy station (validation 2019)
    emb_df = df[df["station_key"] == "embassy"].sort_values("timestamp_local").reset_index(drop=True)
    emb_summary, _ = run_validation_baselines(emb_df, cfg)
    emb_csv = metrics_dir / "baselines_val_2019_embassy.csv"
    emb_summary.to_csv(emb_csv, index=False)

    print("\n=== Stage 1 Validation (2019) Results: phora_durbar ===")
    print(summary_df.to_string(index=False))
    print("\n=== Stage 1 Validation (2019) Results: embassy (replication) ===")
    print(emb_summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

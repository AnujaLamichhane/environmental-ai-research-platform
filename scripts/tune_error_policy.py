"""Phase 2: Investigate and tune error-triggered retraining strictly on 2019 validation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation.replay import run_single_replay


def main() -> int:
    cfg = load_config()
    df = pd.read_parquet(resolve_path(cfg, "processed_dir") / "pm25_hourly.parquet")
    metrics_dir = resolve_path(cfg, "metrics_dir")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("never", "never", {}),
        ("monthly", "monthly", {}),
        ("drift_triggered_adwin", "drift_triggered", {"adwin_delta": 0.002, "cooldown_days": 14}),
        ("error_legacy_tail_1.25", "error_triggered", {"error_ratio": 1.25, "cooldown_days": 14}),
        ("error_oof_global_1.25", "error_triggered_oof", {"error_ratio": 1.25, "cooldown_days": 14}),
        ("error_oof_global_1.50", "error_triggered_oof", {"error_ratio": 1.50, "cooldown_days": 14}),
        ("error_seasonal_1.25", "error_triggered_seasonal", {"error_ratio": 1.25, "cooldown_days": 14}),
        ("error_seasonal_1.50", "error_triggered_seasonal", {"error_ratio": 1.50, "cooldown_days": 14}),
        ("error_seasonal_1.75", "error_triggered_seasonal", {"error_ratio": 1.75, "cooldown_days": 14}),
        ("error_seasonal_2.00", "error_triggered_seasonal", {"error_ratio": 2.00, "cooldown_days": 14}),
    ]

    scenarios = [
        {"name": "natural", "kind": "natural"},
        {"name": "blocks_24_72h", "kind": "repeated_blocks", "min_block_hours": 24, "max_block_hours": 72, "target_missing_rate": 0.15},
    ]

    rows = []
    for station in ["phora_durbar", "embassy"]:
        st_df = df[df["station_key"] == station].sort_values("timestamp_local").reset_index(drop=True)
        for sc in scenarios:
            for imp in ["none", "train_hour_month_median"]:
                for label, pol, p_params in candidates:
                    summary, _ = run_single_replay(
                        hourly_station_df=st_df,
                        cfg=cfg,
                        imputer=imp,
                        policy=pol,
                        scenario_cfg=sc,
                        eval_split="val",
                        seed=42,
                        policy_params=p_params,
                    )
                    summary["station"] = station
                    summary["policy_variant"] = label
                    rows.append(summary)

    out_df = pd.DataFrame(rows)
    out_path = metrics_dir / "phase2_policy_tuning_val_2019.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved Phase 2 policy tuning results: {out_path}\n", flush=True)

    agg = (
        out_df.groupby(["station", "policy_variant"], as_index=False)[
            ["mean_pinball_loss", "mae", "coverage_90_aci", "n_fits", "fit_seconds"]
        ]
        .mean()
        .sort_values(["station", "mean_pinball_loss"])
    )
    print(agg.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

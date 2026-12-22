"""Run controlled validation experiments (imputation x outages x retraining x conformal).

By default, runs exclusively on the 2019 validation split so the 2020-2021 test
split remains frozen until configuration selection is finalized.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation.replay import run_single_replay
from src.visualization.experiment_plots import (
    plot_baseline_comparison,
    plot_imputation_vs_outages,
    plot_retraining_pareto,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run controlled PM2.5 drift & outage experiments.")
    parser.add_argument(
        "--mode",
        choices=["pilot", "full_val"],
        default="pilot",
        help="pilot runs 1 seed across core scenarios; full_val runs all configured seeds on validation.",
    )
    parser.add_argument("--station", default="phora_durbar", choices=["phora_durbar", "embassy"])
    args = parser.parse_args()

    cfg = load_config()
    processed_path = resolve_path(cfg, "processed_dir") / "pm25_hourly.parquet"
    metrics_dir = resolve_path(cfg, "metrics_dir")
    figures_dir = resolve_path(cfg, "figures_dir")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_path)
    st_df = df[df["station_key"] == args.station].sort_values("timestamp_local").reset_index(drop=True)

    # Plot baseline comparison if already generated
    base_csv = metrics_dir / f"baselines_val_2019_{args.station}.csv"
    if base_csv.exists():
        plot_baseline_comparison(
            pd.read_csv(base_csv),
            figures_dir / f"baselines_val_2019_{args.station}.png",
            station_label=args.station,
        )

    imputers = cfg["experiments"]["imputers"]
    policies = cfg["experiments"]["retraining_policies"]
    scenarios = cfg["experiments"]["outage_scenarios"]
    seeds = [int(cfg["project"]["seed"])] if args.mode == "pilot" else [int(s) for s in cfg["project"]["seeds"]]

    if args.mode == "pilot":
        # Focused 4-scenario x 5-imputer x 4-policy matrix (1 seed per injected scenario) = 80 replays
        scenarios = [s for s in scenarios if s["name"] != "mcar_30pct"]

    results = []
    total = sum(
        len(imputers) * len(policies) * (1 if sc["kind"] == "natural" else len(seeds))
        for sc in scenarios
    )
    idx = 0
    for sc in scenarios:
        sc_seeds = [int(cfg["project"]["seed"])] if sc["kind"] == "natural" else seeds
        for sd in sc_seeds:
            for imp in imputers:
                for pol in policies:
                    idx += 1
                    summary, _ = run_single_replay(
                        hourly_station_df=st_df,
                        cfg=cfg,
                        imputer=imp,
                        policy=pol,
                        scenario_cfg=sc,
                        eval_split="val",
                        seed=sd,
                    )
                    summary["station"] = args.station
                    results.append(summary)
                    if idx % 10 == 0 or idx == total:
                        print(f"Progress: {idx}/{total} replays complete", flush=True)

    res_df = pd.DataFrame(results)
    out_csv = metrics_dir / f"experiments_{args.mode}_val_{args.station}.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Saved experiment results: {out_csv}")

    plot_imputation_vs_outages(res_df, figures_dir / f"imputation_vs_outages_{args.mode}_{args.station}.png")
    plot_retraining_pareto(res_df, figures_dir / f"retraining_pareto_{args.mode}_{args.station}.png")

    print("\n=== Summary by Imputer (mean across policies & scenarios) ===")
    print(
        res_df.groupby("imputer")[["mean_pinball_loss", "mae", "rmse", "coverage_90_aci"]]
        .mean()
        .round(4)
        .to_string()
    )
    print("\n=== Summary by Retraining Policy (mean across imputers & scenarios) ===")
    print(
        res_df.groupby("policy")[["mean_pinball_loss", "mae", "coverage_90_raw", "coverage_90_static_cqr", "coverage_90_aci", "n_fits", "fit_seconds"]]
        .mean()
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

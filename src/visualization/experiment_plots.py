"""Visualization helpers for baseline comparison and Stage 8 experimental results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9,
        }
    )


def plot_baseline_comparison(
    baselines_df: pd.DataFrame,
    output_path: Path,
    station_label: str = "phora_durbar",
) -> None:
    """Plot Stage 1 model pinball loss and 90% interval coverage on validation (2019)."""
    _set_style()
    df = baselines_df.sort_values("mean_pinball_loss", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    y = np.arange(len(df))
    axes[0].barh(y, df["mean_pinball_loss"], color="#2b6cb0", alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Pinball Loss (lower is better)")
    axes[0].set_title(f"{station_label}: 2019 Validation Pinball Loss")

    axes[1].barh(y, df["coverage_90"] * 100.0, color="#2f855a", alpha=0.88)
    axes[1].axvline(90.0, color="crimson", ls="--", lw=1.2, label="Nominal 90%")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("Empirical 90% Interval Coverage (%)")
    axes[1].set_title(f"{station_label}: Raw 90% Coverage vs. Nominal")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_imputation_vs_outages(
    exp_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot mean pinball loss across outage scenarios grouped by imputer."""
    _set_style()
    agg = (
        exp_df.groupby(["scenario", "imputer"], as_index=False)["mean_pinball_loss"]
        .mean()
    )
    scenarios = [s for s in ["natural", "mcar_10pct", "mcar_30pct", "blocks_24_72h", "outage_7d"] if s in agg["scenario"].unique()]
    imputers = sorted(agg["imputer"].unique())

    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(scenarios))
    width = 0.15
    for i, imp in enumerate(imputers):
        sub = agg[agg["imputer"] == imp].set_index("scenario").reindex(scenarios)
        offset = (i - (len(imputers) - 1) / 2.0) * width
        ax.bar(x + offset, sub["mean_pinball_loss"], width=width, label=imp)

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylim(0, float(agg["mean_pinball_loss"].max()) * 1.22)
    ax.set_ylabel("Mean Pinball Loss (2019 Val)")
    ax.set_title("Imputation Sensitivity Across Controlled Sensor Outage Scenarios", pad=28)
    ax.legend(
        title="Imputer",
        fontsize=8,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_retraining_pareto(
    exp_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot quality (pinball loss) vs. computational cost (fits / CPU seconds) and calibration."""
    _set_style()
    agg = (
        exp_df.groupby("policy", as_index=False)
        .agg(
            mean_pinball_loss=("mean_pinball_loss", "mean"),
            fit_seconds=("fit_seconds", "mean"),
            n_fits=("n_fits", "mean"),
            cov_raw=("coverage_90_raw", "mean"),
            cov_static=("coverage_90_static_cqr", "mean"),
            cov_aci=("coverage_90_aci", "mean"),
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = {
        "never": "#718096",
        "monthly": "#2b6cb0",
        "error_triggered": "#dd6b20",
        "drift_triggered": "#2f855a",
    }

    for _, row in agg.iterrows():
        p = row["policy"]
        axes[0].scatter(
            row["fit_seconds"],
            row["mean_pinball_loss"],
            s=110,
            color=colors.get(p, "black"),
            label=f"{p} (fits={row['n_fits']:.1f})",
        )
        axes[0].annotate(
            p,
            (row["fit_seconds"], row["mean_pinball_loss"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    axes[0].set_xlabel("Mean Training CPU Seconds per Replay")
    axes[0].set_ylabel("Mean Pinball Loss (lower is better)")
    axes[0].set_title("Retraining Policy Pareto Tradeoff (2019 Val)")
    axes[0].legend(fontsize=8)

    # Bar chart of raw vs static conformal vs ACI coverage
    x = np.arange(len(agg))
    w = 0.25
    axes[1].bar(x - w, agg["cov_raw"] * 100.0, width=w, label="Raw LGBM Quantiles", color="#a0aec0")
    axes[1].bar(x, agg["cov_static"] * 100.0, width=w, label="Static Split Conformal", color="#4299e1")
    axes[1].bar(x + w, agg["cov_aci"] * 100.0, width=w, label="Adaptive Conformal (ACI)", color="#38a169")
    axes[1].axhline(90.0, color="crimson", ls="--", lw=1.2, label="Nominal 90%")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agg["policy"], rotation=15)
    axes[1].set_ylim(50, 102)
    axes[1].set_ylabel("90% Interval Coverage (%)")
    axes[1].set_title("Calibration Comparison Across Retraining Policies")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

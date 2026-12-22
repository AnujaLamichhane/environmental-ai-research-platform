"""Data-quality and exploratory visualizations for the Kathmandu PM2.5 audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.audit import StationAuditResult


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


def plot_coverage_heatmap(
    audits: dict[str, StationAuditResult],
    output_path: Path,
) -> None:
    """Plot year x month valid PM2.5 coverage (%) for each station."""
    _set_style()
    n = len(audits)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 3.8), squeeze=False)
    for ax, (key, res) in zip(axes[0], audits.items()):
        df_m = pd.DataFrame(res.monthly_stats)
        piv = df_m.pivot(index="year", columns="month", values="coverage") * 100.0
        piv = piv.reindex(columns=range(1, 13))
        im = ax.imshow(piv.values, aspect="auto", cmap="YlGn", vmin=0, vmax=100)
        ax.set_title(f"{key} — Monthly Valid PM2.5 Coverage (%)")
        ax.set_xticks(range(12))
        ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index.tolist())
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.iloc[i, j]
                if not np.isnan(val):
                    color = "white" if val > 65 else "black"
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7, color=color)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Valid hours (%)")
    cbar.ax.tick_params(labelsize=8)
    fig.suptitle("Kathmandu PM2.5 Monthly Data Coverage (2017–2021)", y=1.02, fontsize=11)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries_overview(
    series_map: dict[str, pd.Series],
    output_path: Path,
    splits: dict[str, str] | None = None,
) -> None:
    """Plot daily mean PM2.5 with split boundaries and missing-day markers."""
    _set_style()
    n = len(series_map)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.3 * n), sharex=True, squeeze=False)
    colors = {"phora_durbar": "#1f77b4", "embassy": "#d95f02"}

    for ax, (key, s) in zip(axes[:, 0], series_map.items()):
        daily_mean = s.resample("D").mean()
        daily_cov = s.resample("D").apply(lambda x: x.notna().mean())
        ax.plot(
            daily_mean.index,
            daily_mean.values,
            lw=0.8,
            color=colors.get(key, "#2c3e50"),
            label="Daily mean PM2.5",
        )
        # Shade days with <50% hourly coverage
        low_cov = daily_cov < 0.5
        if low_cov.any():
            for dt in daily_cov[low_cov].index:
                ax.axvspan(dt, dt + pd.Timedelta(days=1), color="red", alpha=0.12, lw=0)

        if splits:
            val_start = pd.Timestamp(splits["val_start"])
            test_start = pd.Timestamp(splits["test_start"])
            ax.axvline(val_start, color="black", ls="--", lw=1.0, label="Val start (2019-01)")
            ax.axvline(test_start, color="purple", ls=":", lw=1.2, label="Test start (2020-01)")

        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.set_title(f"{key} — Daily Mean PM2.5 (red shading = day coverage < 50%)")
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    axes[-1, 0].set_xlabel("Local Time (Asia/Kathmandu, +05:45)")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_gap_distribution(
    series_map: dict[str, pd.Series],
    output_path: Path,
) -> None:
    """Plot histogram of contiguous missing-data gap durations."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = {"phora_durbar": "#1f77b4", "embassy": "#d95f02"}

    bins = [0.5, 1.5, 3.5, 6.5, 12.5, 24.5, 72.5, 168.5, 10000]
    labels = ["1h", "2-3h", "4-6h", "7-12h", "13-24h", "1-3d", "3-7d", ">7d"]

    for key, s in series_map.items():
        m = s.isna()
        gaps = m.groupby((~m).cumsum()).sum()
        gaps = gaps[gaps > 0].values
        counts, _ = np.histogram(gaps, bins=bins)
        x = np.arange(len(labels))
        offset = -0.18 if key == "phora_durbar" else 0.18
        axes[0].bar(x + offset, counts, width=0.35, label=key, color=colors.get(key, None), alpha=0.85)

        # Cumulative missing hours contributed by gaps >= duration
        sorted_g = np.sort(gaps)
        cum_hours = np.array([sorted_g[sorted_g >= g].sum() for g in sorted_g])
        axes[1].step(sorted_g, cum_hours, where="post", lw=1.5, label=key, color=colors.get(key, None))

    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=25)
    axes[0].set_ylabel("Number of gap events")
    axes[0].set_title("Contiguous Outage Duration Counts")
    axes[0].legend(fontsize=8)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Minimum gap duration (hours, log scale)")
    axes[1].set_ylabel("Total missing hours from gaps >= d")
    axes[1].set_title("Missing-Hour Burden by Outage Length")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_seasonality_and_shift(
    series_map: dict[str, pd.Series],
    output_path: Path,
) -> None:
    """Plot seasonal profile, diurnal profile, and yearly distribution shift."""
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    colors = {"phora_durbar": "#1f77b4", "embassy": "#d95f02"}

    for key, s in series_map.items():
        c = colors.get(key, None)
        valid = s.dropna()
        # Monthly median + IQR
        mo_med = valid.groupby(valid.index.month).median()
        mo_q25 = valid.groupby(valid.index.month).quantile(0.25)
        mo_q75 = valid.groupby(valid.index.month).quantile(0.75)
        axes[0].plot(mo_med.index, mo_med.values, marker="o", lw=1.5, color=c, label=key)
        axes[0].fill_between(mo_med.index, mo_q25.values, mo_q75.values, color=c, alpha=0.15)

        # Diurnal median
        hr_med = valid.groupby(valid.index.hour).median()
        axes[1].plot(hr_med.index, hr_med.values, marker=".", lw=1.5, color=c, label=key)

        # Yearly median + P90 (shift check)
        yr_med = valid.groupby(valid.index.year).median()
        yr_p90 = valid.groupby(valid.index.year).quantile(0.90)
        axes[2].plot(yr_med.index, yr_med.values, marker="o", lw=1.6, color=c, label=f"{key} median")
        axes[2].plot(yr_p90.index, yr_p90.values, marker="^", ls="--", lw=1.2, color=c, alpha=0.8, label=f"{key} P90")

    axes[0].set_xticks(range(1, 13))
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("PM2.5 (µg/m³)")
    axes[0].set_title("Seasonal Cycle (Median & IQR)")
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(range(0, 24, 3))
    axes[1].set_xlabel("Local Hour (Asia/Kathmandu)")
    axes[1].set_title("Diurnal Cycle (Median)")
    axes[1].legend(fontsize=8)

    axes[2].set_xticks(sorted({y for s in series_map.values() for y in s.dropna().index.year.unique()}))
    axes[2].set_xlabel("Year")
    axes[2].set_title("Year-to-Year Shift (Median & P90)")
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_audit_plots(
    audits: dict[str, StationAuditResult],
    series_map: dict[str, pd.Series],
    figures_dir: Path,
    splits: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate and save all data-audit figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        figures_dir / "audit_coverage_heatmap.png",
        figures_dir / "audit_timeseries_overview.png",
        figures_dir / "audit_gap_distribution.png",
        figures_dir / "audit_seasonality_shift.png",
    ]
    plot_coverage_heatmap(audits, paths[0])
    plot_timeseries_overview(series_map, paths[1], splits=splits)
    plot_gap_distribution(series_map, paths[2])
    plot_seasonality_and_shift(series_map, paths[3])
    return paths

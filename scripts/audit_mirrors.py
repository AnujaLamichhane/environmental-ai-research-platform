"""Reproduce the Phase 0 data-quality figures.
Usage: git clone https://github.com/hbvj99/EPAAirPollution.git
       git clone https://github.com/Anushil007/PM2.5-Forecasting-using-Tiny-ML.git
       python scripts/audit_mirrors.py EPAAirPollution PM2.5-Forecasting-using-Tiny-ML
"""
import sys
from pathlib import Path
import pandas as pd


def report(name, times, values, valid):
    s = pd.Series(values.where(valid).values, index=times).groupby(level=0).mean().sort_index()
    s = s[s.first_valid_index():s.last_valid_index()]
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
    m = s.isna()
    gaps = m.groupby((~m).cumsum()).sum()
    gaps = gaps[gaps > 0]
    print(
        f"{name}: {s.index.min():%Y-%m-%d} to {s.index.max():%Y-%m-%d}, "
        f"missing {m.mean():.1%}, gaps>24h {(gaps > 24).sum()}, longest {gaps.max()} h"
    )


if __name__ == "__main__":
    airnow, mirror = Path(sys.argv[1]), Path(sys.argv[2])
    for f in sorted(airnow.glob("*PM2.5*.csv")):
        d = pd.read_csv(f)
        v = d["Raw Conc."]
        report(
            f.stem,
            pd.to_datetime(d["Date (LT)"], format="mixed"),
            v,
            (d["QC Name"] == "Valid") & (v >= 0) & (v < 1000),
        )
    for n in ["embassy", "durbar", "hadigaun"]:
        d = pd.read_csv(mirror / "raw" / f"raw_data_{n}.csv")
        d = d[d.parameter == "pm25"]
        report(
            f"openaq_{n}",
            pd.to_datetime(d.datetime, utc=True),
            d.value,
            (d.value >= 0) & (d.value < 1000),
        )

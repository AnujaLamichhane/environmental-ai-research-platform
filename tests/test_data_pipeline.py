"""Tests for raw data audit, ingestion, timezone alignment, and DuckDB outputs."""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.data.audit import audit_station_csv
from src.data.ingest import compute_causal_hours_since_valid, run_ingestion_pipeline


def test_raw_csvs_present():
    cfg = load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    for info in cfg["data"]["stations"].values():
        assert (raw_dir / info["filename"]).exists()


def test_audit_station_schema_and_gate():
    cfg = load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    info = cfg["data"]["stations"]["phora_durbar"]
    res, series = audit_station_csv(
        raw_dir / info["filename"],
        station_key="phora_durbar",
        local_tz=cfg["data"]["local_timezone"],
    )
    assert res.pm25_utc_local_mismatch_count == 0
    assert res.pm25_off_hour_local_count == 0
    assert res.acceptance_gate_passed is True
    assert series.index.is_monotonic_increasing


def test_causal_hours_since_valid():
    idx = pd.date_range("2020-01-01", periods=6, freq="h", tz="Asia/Kathmandu")
    obs = pd.Series([False, True, False, False, True, False], index=idx)
    res = compute_causal_hours_since_valid(obs)
    assert pd.isna(res.iloc[0])
    assert res.iloc[1] == 0.0
    assert res.iloc[2] == 1.0
    assert res.iloc[3] == 2.0
    assert res.iloc[4] == 0.0
    assert res.iloc[5] == 1.0


def test_ingestion_pipeline_outputs():
    cfg = load_config()
    outputs = run_ingestion_pipeline(cfg)
    assert outputs["interim_parquet"].exists()
    assert outputs["processed_parquet"].exists()
    assert outputs["duckdb"].exists()

    df = pd.read_parquet(outputs["processed_parquet"])
    assert {"station_key", "timestamp_local", "pm25", "is_observed", "split"}.issubset(df.columns)
    # Missing values must NOT be automatically filled
    assert df["pm25"].isna().sum() > 0
    assert (df["pm25"].notna() == df["is_observed"]).all()

    # Check chronological split boundaries
    for _, st in df.groupby("station_key"):
        assert st["timestamp_local"].is_monotonic_increasing
        tr = st[st["split"] == "train"]["timestamp_local"]
        va = st[st["split"] == "val"]["timestamp_local"]
        te = st[st["split"] == "test"]["timestamp_local"]
        assert tr.max() < va.min()
        assert va.max() < te.min()

    # Check DuckDB views
    con = duckdb.connect(str(outputs["duckdb"]), read_only=True)
    try:
        cnt = con.execute("SELECT COUNT(*) FROM pm25_hourly").fetchone()[0]
        assert cnt == len(df)
        yr_cov = con.execute("SELECT * FROM v_yearly_coverage").fetchdf()
        assert len(yr_cov) >= 8
    finally:
        con.close()

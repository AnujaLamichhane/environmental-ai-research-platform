"""CLI script to run raw CSV ingestion and generate Parquet/DuckDB outputs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import duckdb
from src.config import load_config
from src.data.ingest import run_ingestion_pipeline


def main() -> int:
    cfg = load_config()
    outputs = run_ingestion_pipeline(cfg)
    for name, path in outputs.items():
        print(f"Created {name}: {path}")

    con = duckdb.connect(str(outputs["duckdb"]), read_only=True)
    try:
        print("\nDuckDB yearly coverage summary:")
        print(con.execute("SELECT * FROM v_yearly_coverage").fetchdf().to_string(index=False))
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

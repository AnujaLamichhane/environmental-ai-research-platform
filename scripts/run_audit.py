"""Execute raw data audit, generate reports, and render diagnostic figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.audit import (
    audit_station_csv,
    audit_to_json_dict,
    compare_stations,
    format_audit_markdown,
)
from src.visualization.audit_plots import generate_all_audit_plots


def main() -> int:
    cfg = load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    reports_dir = resolve_path(cfg, "reports_dir")
    figures_dir = resolve_path(cfg, "figures_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)

    tz = cfg["data"]["local_timezone"]
    min_v = cfg["data"]["valid_range_pm25"]["min_inclusive"]
    max_v = cfg["data"]["valid_range_pm25"]["max_exclusive"]
    gate_years = cfg["data"]["acceptance_gate"]["years"]
    gate_cov = cfg["data"]["acceptance_gate"]["min_valid_coverage"]

    audits = {}
    series_map = {}
    for station_key, info in cfg["data"]["stations"].items():
        csv_path = raw_dir / info["filename"]
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing raw CSV: {csv_path}")
        res, series = audit_station_csv(
            csv_path=csv_path,
            station_key=station_key,
            local_tz=tz,
            min_valid=min_v,
            max_valid_exclusive=max_v,
            gate_years=gate_years,
            gate_min_coverage=gate_cov,
        )
        audits[station_key] = res
        series_map[station_key] = series

    comparison = compare_stations(series_map)
    md_text = format_audit_markdown(audits, comparison, gate_years, gate_cov)
    json_payload = audit_to_json_dict(audits, comparison)

    md_path = reports_dir / "data_audit.md"
    json_path = reports_dir / "data_audit.json"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    fig_paths = generate_all_audit_plots(
        audits=audits,
        series_map=series_map,
        figures_dir=figures_dir,
        splits=cfg["splits"],
    )

    print(f"Audit report saved: {md_path}")
    print(f"Audit JSON saved:   {json_path}")
    for fp in fig_paths:
        print(f"Figure saved:       {fp}")
    for key, res in audits.items():
        print(
            f"[{key}] gate_passed={res.acceptance_gate_passed} | "
            f"valid={res.pm25_valid_count}/{res.pm25_grid_hours} "
            f"(missing={res.pm25_grid_missing_rate:.2%}) | "
            f"longest_gap={res.pm25_longest_gap_hours}h"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Configuration loading and path resolution helpers."""

from pathlib import Path
from typing import Any
import yaml


def get_project_root() -> Path:
    """Return the repository root directory regardless of current working directory."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML project configuration and resolve relative directory paths."""
    root = get_project_root()
    path = Path(config_path) if config_path is not None else root / "configs" / "project.yaml"
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = root
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a configured path under `paths` against the repository root."""
    root = Path(cfg["_root"])
    rel = Path(cfg["paths"][key])
    return rel if rel.is_absolute() else root / rel

"""Configuration loading and path resolution."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load the YAML configuration and resolve project-relative paths."""
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    config_path = config_path.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The configuration file must contain a mapping")

    config = deepcopy(config)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(PROJECT_ROOT)

    paths = config["paths"]
    for key in ("data_dir", "artifacts_dir", "reports_dir"):
        raw = Path(paths[key])
        resolved = raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()
        paths[key] = str(resolved)

    train = [int(x) for x in config["dataset"]["train_records"]]
    test = [int(x) for x in config["dataset"]["test_records"]]
    overlap = sorted(set(train).intersection(test))
    if overlap:
        raise ValueError(f"Training and test records overlap: {overlap}")
    config["dataset"]["train_records"] = train
    config["dataset"]["test_records"] = test
    return config


def record_name(record: int) -> str:
    """Return the three-digit MIT-BIH record identifier."""
    return f"{int(record):03d}"

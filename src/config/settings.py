from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    paths = config.get("paths", {})
    for key, value in paths.items():
        paths[key] = str((ROOT_DIR / value).resolve())
    config["paths"] = paths

    return config

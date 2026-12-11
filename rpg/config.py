"""Read the release configuration without changing checkpoint tensor names."""

import json
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rpg_vit_b.json"


def config_arguments(path):
    with Path(path).open() as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    arguments = []
    for key, value in config.items():
        if value is None:
            continue
        arguments.append("--" + key)
        values = value if isinstance(value, list) else [value]
        arguments.extend(str(item) for item in values)
    return arguments


def load_args(config_path=DEFAULT_CONFIG, overrides=()):
    from rpg.engine import parse_args

    return parse_args(config_arguments(config_path) + list(overrides))

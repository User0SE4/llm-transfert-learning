"""Utility functions for experiment configuration and result saving."""

import json
from pathlib import Path

import yaml


def load_config(config_path):
    """Load experiment configuration from a YAML file."""

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_json(data, output_path):
    """Save experiment results to a JSON file."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
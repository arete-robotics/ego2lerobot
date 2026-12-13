"""Writing LeRobot v3 data files the way LeRobot itself writes them."""
from __future__ import annotations

from pathlib import Path


def lerobot_schema(features: dict):
    """The Arrow schema LeRobot reads data files with (a feature of shape [1] is a plain value, not a list of one),
    with the Hugging Face features in its metadata. Video features are not stored in data files and are skipped."""
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    return get_hf_features_from_features({k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()
                                          if v["dtype"] != "video"}).arrow_schema


def write_data(table, path: Path, features: dict | None = None) -> None:
    """Write one data file with a row group per episode (as LeRobot's writer does, so episodes can be read on their
    own). With `features` (meta/info.json), the embedded Hugging Face features are rebuilt to describe them."""
    from lerobot.datasets.io_utils import write_table_one_row_group_per_episode
    if features is not None:
        table = table.replace_schema_metadata(lerobot_schema(features).metadata)
    write_table_one_row_group_per_episode(table, Path(path))

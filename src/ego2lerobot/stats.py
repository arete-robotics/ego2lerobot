"""Quantiles in meta/stats.json taken over all frames.

LeRobot computes q01, q10, q50, q90 and q99 for each episode and then, in `aggregate_stats`, combines the episodes'
values: 0.4 to 0.6 average them, weighted by episode length; 0.7 keeps the lowest of them for q01 to q50 and the
highest for q90 and q99. Neither is a quantile of the whole dataset. When episodes differ (a hand that is absent in
some of them and fills its columns with zeros, or episodes of very different lengths), averaged q01 and q99 sit well
inside the data and quantile normalisation sends a large share of frames outside [-1, 1]; the lowest and highest
values sit well outside it and squeeze most frames into a small part of the range, and q50 is the lowest episode
median. `fix_quantiles` recomputes the five quantiles of every numeric feature from all frames, with
`numpy.quantile`. min, max, mean, std and count are left as LeRobot wrote them: they aggregate
exactly. Frames whose hand is absent are counted like any other frame, as they are for min, max, mean and std: the
statistics describe the columns as stored, which is what a model normalised with them sees. Per-episode statistics
in meta/episodes are per episode already and are not touched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

QUANTILES = (("q01", 0.01), ("q10", 0.10), ("q50", 0.50), ("q90", 0.90), ("q99", 0.99))
NUMERIC = ("float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "bool")


def frame_quantiles(x: np.ndarray) -> dict[str, np.ndarray]:
    """q01, q10, q50, q90 and q99 of `x` over its first axis (frames); a 1-D `x` is one value per frame."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return {name: np.quantile(x, q, axis=0) for name, q in QUANTILES}


def read_column(files: list[Path], key: str, width: int) -> np.ndarray:
    """All frames of one feature, as (frames, width) float64, in file order."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parts = []
    for f in files:
        col = pq.read_table(f, columns=[key]).column(key).combine_chunks()
        while pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type) or pa.types.is_large_list(col.type):
            col = pc.list_flatten(col)
        parts.append(np.asarray(col.to_numpy(zero_copy_only=False), np.float64).reshape(-1, width))
    return np.concatenate(parts) if parts else np.zeros((0, width))


def fix_quantiles(dataset: str | Path) -> list[str]:
    """Rewrite q01..q99 in `dataset`/meta/stats.json from all frames in data/; return the features changed.

    Only numeric features that are stored in the data files and already have statistics are changed. Videos and
    images keep LeRobot's sampled statistics."""
    import pyarrow.parquet as pq

    root = Path(dataset)
    stats_path = root / "meta" / "stats.json"
    if not stats_path.exists():
        return []
    info = json.loads((root / "meta" / "info.json").read_text())
    stats = json.loads(stats_path.read_text())
    files = sorted(root.glob("data/*/*.parquet"))
    if not files:
        return []
    stored = set(pq.read_schema(files[0]).names)
    changed = []
    for key, feature in info.get("features", {}).items():
        if feature.get("dtype") not in NUMERIC or key not in stored or key not in stats:
            continue
        width = int(np.prod(feature.get("shape") or [1]))
        x = read_column(files, key, width)
        if not len(x):
            continue
        shape = np.asarray(stats[key].get("min", np.zeros(width))).shape or (1,)
        for name, value in frame_quantiles(x).items():
            stats[key][name] = value.reshape(shape).tolist()
        changed.append(key)
    if changed:
        tmp = stats_path.with_name(stats_path.name + ".tmp")
        tmp.write_text(json.dumps(stats, indent=4))
        tmp.replace(stats_path)
    return changed

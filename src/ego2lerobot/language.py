"""Sub-steps in LeRobot's own language columns, in the layout that `lerobot-annotate` writes.

LeRobot keeps language annotations in two columns of data/*/*.parquet, declared in meta/info.json with dtype
"language" (lerobot.datasets.language):

  language_persistent  per frame, the list of the episode's persistent rows (the same list on every frame of an
                       episode). A row is {role, content, style, timestamp, camera, tool_calls}; a row of style
                       "subtask" is the sub-step that starts at `timestamp` (seconds from the episode start) and lasts
                       until the next one.
  language_events      per frame, the rows that fire at that frame (none here).

Every episode `run --segment action` or `stereo` writes is one sub-step. Its persistent list holds one row:
{"role": "assistant", "content": <the episode's task>, "style": "subtask", "timestamp": <its first frame>,
"camera": null, "tool_calls": null}. Episodes made with --segment fixed are not sub-steps and get empty lists.
The task, meta/tasks.parquet and meta/episodes_info.json stay as they were.

LeRobot versions that do not know the "language" dtype cannot load a dataset that declares it; for those, leave the
columns out (`--no-language-columns`).
"""
from __future__ import annotations

import json
from pathlib import Path

PERSISTENT, EVENTS = "language_persistent", "language_events"


def supported() -> bool:
    """True if the installed LeRobot reads language columns."""
    try:
        from lerobot.datasets import language  # noqa: F401
    except ImportError:
        return False
    return True


def _types():
    import pyarrow as pa
    head = [pa.field("role", pa.string(), nullable=False), pa.field("content", pa.string()), pa.field("style", pa.string())]
    tail = [pa.field("camera", pa.string()), pa.field("tool_calls", pa.list_(pa.string()))]
    persistent = pa.list_(pa.struct(head + [pa.field("timestamp", pa.float32(), nullable=False)] + tail))
    return persistent, pa.list_(pa.struct(head + tail))


def subtask_row(text: str, timestamp: float) -> dict:
    return {"role": "assistant", "content": text, "style": "subtask", "timestamp": float(timestamp), "camera": None,
            "tool_calls": None}


def write_language(dataset: str | Path) -> dict:
    """(Re)write both language columns of every data file of `dataset` from meta/episodes_info.json, and declare them
    in meta/info.json. Returns {"episodes_with_subtask": n, "files": n}; {"skipped": reason} if LeRobot lacks them."""
    if not supported():
        return {"skipped": "the installed LeRobot has no language columns"}
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.language import language_feature_info
    try:
        from lerobot.datasets.io_utils import write_table_one_row_group_per_episode as write_table
    except ImportError:
        write_table = pq.write_table

    dataset = Path(dataset)
    episodes = json.loads((dataset / "meta" / "episodes_info.json").read_text())
    texts = {e["episode_index"]: e["task"] for e in episodes if "cuts" in e and e.get("task")}  # sub-steps only
    persistent_type, events_type = _types()
    files = sorted(dataset.glob("data/*/*.parquet"))
    for path in files:
        table = pq.read_table(path)
        table = table.drop_columns([c for c in (PERSISTENT, EVENTS) if c in table.column_names])
        eps, times = table.column("episode_index").to_pylist(), table.column("timestamp").to_pylist()
        start = {}
        for e, t in zip(eps, times):
            start[e] = min(t, start.get(e, t))
        rows = {e: [subtask_row(texts[e], start[e])] if e in texts else [] for e in start}
        table = table.append_column(PERSISTENT, pa.array([rows[e] for e in eps], type=persistent_type))
        table = table.append_column(EVENTS, pa.array([[] for _ in eps], type=events_type))
        write_table(table, path)
    info_path = dataset / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"].update(language_feature_info())
    info_path.write_text(json.dumps(info, indent=4))
    return {"episodes_with_subtask": len(texts), "files": len(files)}


def has_language(dataset: str | Path) -> bool:
    info = json.loads((Path(dataset) / "meta" / "info.json").read_text())
    return PERSISTENT in info.get("features", {})

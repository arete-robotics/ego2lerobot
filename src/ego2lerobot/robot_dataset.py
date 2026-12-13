"""Turn an ego2lerobot dataset (LeRobot v3) into a robot dataset: same frames, videos and hand labels, plus joint
states and actions for one or two arms.

Columns added per frame:
  observation.state       arm joints and gripper of each arm (left arm first)
  action                  the next frame's observation.state (LeRobot's convention for joint-position control)
  observation.robot.tool  target tool pose in each arm's base frame: position, tool x and y axes, opening (metres)
  observation.robot.valid 1 where the arm reached the tool target within 2 cm and 35° (SO-101 with --orientation
                          hand: 35° of the pointing direction only), on frames where the hand was tracked or that lie
                          in a gap of at most 0.5 s filled by interpolation

Statistics of the new columns are computed and aggregated over episodes with LeRobot's own functions. The human
end-effector action of the source dataset is dropped (it is the next frame's observation.hands.ee). Videos are
hard-linked when source and output are on the same disk, and copied otherwise.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .robot import MENAGERIE_COMMIT, ROBOTS, SIDES, TOOL_NAMES, Arm, quality, retarget_episode

REPO_ID = "local/ego2lerobot"


def names(arm: Arm, sides: tuple[str, ...]) -> tuple[list[str], list[str]]:
    joints = list(arm.spec.joints) + ["gripper"]
    state = [f"{s}_{j}" for s in sides for j in joints] if len(sides) > 1 else joints
    tool = [f"{s}_{n}" for s in sides for n in TOOL_NAMES] if len(sides) > 1 else list(TOOL_NAMES)
    return state, tool


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def lerobot_schema(features: dict):
    """The Arrow schema LeRobot reads data files with (a feature of shape [1] is a plain value, not a list of one),
    with the Hugging Face features in its metadata."""
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    return get_hf_features_from_features({k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()}).arrow_schema


def column(x: np.ndarray):
    """(N, D) float32 → an Arrow column as LeRobot stores it: values when D is 1, fixed-size lists otherwise."""
    import pyarrow as pa
    if x.shape[1] == 1:
        return pa.array(x[:, 0], type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1), type=pa.float32()), x.shape[1])


def subset(src: Path, dst: Path, episodes: list[int]) -> None:
    """A complete LeRobot dataset at `dst` holding only `episodes` of `src`, renumbered from 0 (LeRobot's own
    delete_episodes: indices, tasks, statistics, splits and videos), with ego2lerobot's meta/episodes_info.json cut
    to match (each entry keeps its old number as source_episode_index)."""
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    source = LeRobotDataset(REPO_ID, root=src)
    drop = [e for e in range(source.meta.total_episodes) if e not in episodes]
    delete_episodes(source, drop, output_dir=dst, repo_id=REPO_ID)
    new = {old: k for k, old in enumerate(episodes)}
    for f in (src / "meta").iterdir():
        if not f.is_file() or (dst / "meta" / f.name).exists():
            continue
        if f.name == "episodes_info.json":
            kept = [{**e, "episode_index": new[e["episode_index"]], "source_episode_index": e["episode_index"]}
                    for e in json.loads(f.read_text()) if e["episode_index"] in new]
            (dst / "meta" / f.name).write_text(json.dumps(sorted(kept, key=lambda e: e["episode_index"]), indent=1,
                                                          ensure_ascii=False))
        else:
            shutil.copy2(f, dst / "meta" / f.name)


def convert(src: str | Path, out: str | Path, robot: str = "franka", hands: str = "both", pitch: float = 45.0,
            orientation: str = "topdown", episodes: list[int] | None = None, overwrite: bool = False) -> dict:
    """Write the robot version of the dataset at `src` to `out`. `hands`: "both", "left" or "right". `orientation`:
    "topdown" (the gripper points down and turns with the hand) or "hand" (the gripper copies the hand's whole
    orientation). `episodes` limits the work to those episode indices (for a quick look): `out` is then a complete
    dataset of only those episodes, numbered from 0, and meta/robot.json lists their numbers in `src`."""
    from .outdir import check_output

    src, out = Path(src), Path(out)
    check_output(out, [src], overwrite, sources=[src])
    total = json.loads((src / "meta" / "info.json").read_text())["total_episodes"]
    if episodes is None or sorted(set(episodes)) == list(range(total)):
        return _convert(src, out, robot, hands, pitch, orientation)
    episodes = sorted(set(int(e) for e in episodes))
    missing = [e for e in episodes if not 0 <= e < total]
    if missing:
        raise SystemExit(f"{src} has episodes 0 to {total - 1}; no episode {', '.join(map(str, missing))}")
    tmp = out.with_name(f".{out.name}.subset")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        subset(src, tmp, episodes)
        return _convert(tmp, out, robot, hands, pitch, orientation, source_episodes=episodes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _convert(src: Path, out: Path, robot: str, hands: str, pitch: float, orientation: str,
             source_episodes: list[int] | None = None) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
    from lerobot.datasets.io_utils import write_table_one_row_group_per_episode

    from .outdir import clear_output

    spec = ROBOTS[robot]
    sides = SIDES if hands == "both" else (hands,)
    info = json.loads((src / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    arms = {s: Arm(spec) for s in sides}
    state_names, tool_names = names(arms[sides[0]], sides)
    new_cols = ("observation.state", "action", "observation.robot.tool", "observation.robot.valid")
    dims = {"observation.state": state_names, "action": state_names, "observation.robot.tool": tool_names,
            "observation.robot.valid": list(sides)}
    feats = info["features"]
    feats.pop("action", None)
    for c, n in dims.items():
        feats[c] = {"dtype": "float32", "shape": [len(n)], "names": n}
    new_feats = {c: {**feats[c], "shape": tuple(feats[c]["shape"])} for c in new_cols}
    schema = lerobot_schema({k: v for k, v in feats.items() if v["dtype"] != "video"})
    clear_output(out)
    (out / "meta").mkdir(parents=True)

    per_episode: dict[int, dict] = {}
    paths_all = []
    for data_file in sorted((src / "data").rglob("*.parquet")):
        table = pq.read_table(data_file)
        ep = table["episode_index"].to_numpy()
        kp3d = np.stack(table["observation.hands.kp3d"].to_numpy(zero_copy_only=False)).reshape(-1, 2, 21, 3)
        valid = np.stack(table["observation.hands.valid"].to_numpy(zero_copy_only=False))
        cols = {c: np.zeros((len(ep), len(dims[c])), np.float32) for c in new_cols}
        for e in np.unique(ep):
            rows = np.flatnonzero(ep == e)
            paths = retarget_episode(arms, kp3d[rows], valid[rows], fps, pitch, sides, orientation)
            paths_all.extend(paths.values())
            state = np.concatenate([np.column_stack([paths[s].q, paths[s].grip]) for s in sides], 1)
            cols["observation.state"][rows] = state
            cols["action"][rows] = np.vstack([state[1:], state[-1:]])
            cols["observation.robot.tool"][rows] = np.concatenate([paths[s].tool for s in sides], 1)
            cols["observation.robot.valid"][rows] = np.column_stack([paths[s].valid for s in sides])
            per_episode[int(e)] = {"quality": quality(list(paths.values()), fps),
                                   "stats": compute_episode_stats({c: cols[c][rows] for c in new_cols}, new_feats)}
        if "action" in table.column_names:
            table = table.drop(["action"])
        for c in new_cols:
            table = table.append_column(c, column(cols[c]))
        target = out / data_file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_table_one_row_group_per_episode(table.select(schema.names).cast(schema), target)

    # meta/info.json
    info["robot_type"] = robot if len(sides) == 1 else f"bi_{robot}"
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    # meta/stats.json: the new columns' statistics aggregated over episodes as LeRobot does it
    stats = json.loads((src / "meta" / "stats.json").read_text())
    stats.pop("action", None)
    overall = aggregate_stats([v["stats"] for _, v in sorted(per_episode.items())])
    for c in new_cols:
        stats[c] = {k: v.tolist() for k, v in overall[c].items()}
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))

    # meta/episodes: per-episode statistics for the new columns
    for ep_file in sorted((src / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(ep_file)
        idx = t["episode_index"].to_numpy()
        t = t.drop([n for n in t.column_names if n.startswith("stats/action/")])
        for c in new_cols:
            for k in overall[c]:
                kind = pa.int64() if k == "count" else pa.float64()
                vals = [per_episode[int(i)]["stats"][c][k].tolist() for i in idx]
                t = t.append_column(f"stats/{c}/{k}", pa.array(vals, type=pa.list_(kind)))
        target = out / ep_file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, target)

    for f in (src / "meta").iterdir():
        if f.is_file() and f.name not in ("info.json", "stats.json"):
            shutil.copy2(f, out / "meta" / f.name)
    for v in (src / "videos").rglob("*.mp4"):
        link_or_copy(v, out / v.relative_to(src))

    summary = {"robot": robot, "hands": list(sides), "orientation": orientation, "pitch_deg": pitch, "episodes": len(per_episode),
               **quality(paths_all, fps)}
    robot_meta = {"summary": summary, **({"source_episodes": source_episodes} if source_episodes else {}),
                  "menagerie_commit": MENAGERIE_COMMIT, "model": f"{spec.folder}/{spec.xml}",
                  "model_licence": spec.licence, "scale": spec.scale, "work_centre": spec.centre,
                  "base_spacing": spec.spacing if len(sides) > 1 else 0.0, "tilt_deg": spec.tilt, "joint_speed_limit": spec.vmax,
                  "episodes": {str(e): v["quality"] for e, v in sorted(per_episode.items())}}
    (out / "meta" / "robot.json").write_text(json.dumps(robot_meta, indent=1))
    print(json.dumps(summary))
    return summary

"""Turn an ego2lerobot dataset (LeRobot v3) into a robot dataset: same frames, videos and hand labels, plus joint
states and actions for one or two arms.

Columns added per frame:
  observation.state       arm joints and gripper of each arm (left arm first)
  action                  the next frame's observation.state (LeRobot's convention for joint-position control)
  observation.robot.tool  target tool pose in each arm's base frame: position, tool x and y axes, opening (metres)
  observation.robot.valid 1 where the hand was held and the arm reached it within 2 cm

The human end-effector action of the source dataset is dropped (it is the next frame's observation.hands.ee).
Videos are hard-linked, not copied, when source and output are on the same disk.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .robot import MENAGERIE_COMMIT, ROBOTS, SIDES, TOOL_NAMES, Arm, quality, retarget_episode

STATS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def feature_stats(x: np.ndarray) -> dict:
    """LeRobot-style statistics of `x` (N, D), per dimension."""
    x = x.astype(np.float64)
    q = np.quantile(x, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)]),
            "q01": q[0], "q10": q[1], "q50": q[2], "q90": q[3], "q99": q[4]}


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


def convert(src: str | Path, out: str | Path, robot: str = "franka", hands: str = "both", pitch: float = 45.0,
            orientation: str = "topdown", episodes: list[int] | None = None) -> dict:
    """Write the robot version of the dataset at `src` to `out`. `hands`: "both", "left" or "right". `orientation`:
    "topdown" (the gripper points down and turns with the hand) or "hand" (the gripper copies the hand's whole
    orientation). `episodes` limits the work to those episode indices (for a quick look); the output then holds only
    those rows and no videos."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, out = Path(src), Path(out)
    spec = ROBOTS[robot]
    sides = SIDES if hands == "both" else (hands,)
    info = json.loads((src / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    arms = {s: Arm(spec) for s in sides}
    state_names, tool_names = names(arms[sides[0]], sides)
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)

    new_cols = ("observation.state", "action", "observation.robot.tool", "observation.robot.valid")
    gathered = {c: [] for c in new_cols}
    per_episode: dict[int, dict] = {}
    paths_all = []
    for data_file in sorted((src / "data").rglob("*.parquet")):
        table = pq.read_table(data_file)
        ep = table["episode_index"].to_numpy()
        keep = np.isin(ep, episodes) if episodes is not None else np.ones(len(ep), bool)
        if not keep.any():
            continue
        table = table.filter(pa.array(keep))
        ep = ep[keep]
        kp3d = np.stack(table["observation.hands.kp3d"].to_numpy(zero_copy_only=False)).reshape(-1, 2, 21, 3)
        valid = np.stack(table["observation.hands.valid"].to_numpy(zero_copy_only=False))
        cols = {c: np.zeros((len(ep), d), np.float32) for c, d in
                zip(new_cols, (len(state_names), len(state_names), len(tool_names), len(sides)))}
        for e in np.unique(ep):
            rows = np.flatnonzero(ep == e)
            paths = retarget_episode(arms, kp3d[rows], valid[rows], fps, pitch, sides, orientation)
            paths_all.extend(paths.values())
            state = np.concatenate([np.column_stack([paths[s].q, paths[s].grip]) for s in sides], 1)
            cols["observation.state"][rows] = state
            cols["action"][rows] = np.vstack([state[1:], state[-1:]])
            cols["observation.robot.tool"][rows] = np.concatenate([paths[s].tool for s in sides], 1)
            cols["observation.robot.valid"][rows] = np.column_stack([paths[s].valid for s in sides])
            per_episode[int(e)] = {"rows": rows, "file": data_file, "quality": quality(list(paths.values()), fps)}
            for c in new_cols:
                per_episode[int(e)].setdefault("stats", {})[c] = feature_stats(cols[c][rows])
        if "action" in table.column_names:
            table = table.drop(["action"])
        for c in new_cols:
            table = table.append_column(c, pa.array(list(cols[c]), type=pa.list_(pa.float32(), cols[c].shape[1])))
            gathered[c].append(cols[c])
        target = out / data_file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)

    # meta/info.json
    feats = info["features"]
    feats.pop("action", None)
    dims = {"observation.state": state_names, "action": state_names, "observation.robot.tool": tool_names,
            "observation.robot.valid": list(sides)}
    for c, n in dims.items():
        feats[c] = {"dtype": "float32", "shape": [len(n)], "names": n}
    info["robot_type"] = robot if len(sides) == 1 else f"bi_{robot}"
    if episodes is not None:
        info["total_episodes"] = len(per_episode)
        info["total_frames"] = int(sum(len(v["rows"]) for v in per_episode.values()))
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    # meta/stats.json: exact statistics over all frames for the new columns
    stats = json.loads((src / "meta" / "stats.json").read_text())
    stats.pop("action", None)
    for c in new_cols:
        stats[c] = {k: v.tolist() for k, v in feature_stats(np.concatenate(gathered[c])).items()}
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))

    # meta/episodes: per-episode statistics for the new columns
    for ep_file in sorted((src / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(ep_file)
        idx = t["episode_index"].to_numpy()
        if episodes is not None:
            t = t.filter(pa.array(np.isin(idx, episodes)))
            idx = t["episode_index"].to_numpy()
        t = t.drop([n for n in t.column_names if n.startswith("stats/action/")])
        for c in new_cols:
            for k in STATS:
                vals = [per_episode[int(i)]["stats"][c][k].astype(np.float64 if k != "count" else np.int64) for i in idx]
                kind = pa.int64() if k == "count" else pa.float64()
                t = t.append_column(f"stats/{c}/{k}", pa.array([list(v) for v in vals], type=pa.list_(kind)))
        target = out / ep_file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, target)

    for f in (src / "meta").iterdir():
        if f.is_file() and f.name not in ("info.json", "stats.json"):
            shutil.copy2(f, out / "meta" / f.name)
    if episodes is None:
        for v in (src / "videos").rglob("*.mp4"):
            link_or_copy(v, out / v.relative_to(src))

    summary = {"robot": robot, "hands": list(sides), "orientation": orientation, "pitch_deg": pitch, "episodes": len(per_episode),
               **quality(paths_all, fps)}
    robot_meta = {"summary": summary, "menagerie_commit": MENAGERIE_COMMIT, "model": f"{spec.folder}/{spec.xml}",
                  "model_licence": spec.licence, "scale": spec.scale, "work_centre": spec.centre,
                  "base_spacing": spec.spacing if len(sides) > 1 else 0.0, "tilt_deg": spec.tilt, "joint_speed_limit": spec.vmax,
                  "episodes": {str(e): v["quality"] for e, v in sorted(per_episode.items())}}
    (out / "meta" / "robot.json").write_text(json.dumps(robot_meta, indent=1))
    print(json.dumps(summary))
    return summary

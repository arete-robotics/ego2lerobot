"""Replay a robot dataset written by robot_dataset.convert in MuJoCo, next to the first-person video it came from.

The left half of each frame is the wearer's view, the right half the arms seen from behind, roughly from where the
wearer stood. A small sphere marks each tool target: green where the arm reached it, red where it did not.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow as pa

from .robot import MENAGERIE_PATH, ROBOTS, SIDES, menagerie


def scene(robot: str, sides: list[str], spacing: float, root: Path = MENAGERIE_PATH):
    """MuJoCo model with one arm per side, named "<side>/...", standing on a floor."""
    import mujoco

    spec = ROBOTS[robot]
    world = mujoco.MjSpec()
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.visual.global_.offwidth, world.visual.global_.offheight = 1920, 1080
    floor = world.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                              rgb1=[0.86, 0.87, 0.89], rgb2=[0.80, 0.81, 0.84], width=512, height=512)
    world.add_material(name="floor", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.05)
    world.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                      rgb1=[0.97, 0.97, 0.98], rgb2=[0.86, 0.88, 0.91], width=256, height=256)
    world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor")
    world.worldbody.add_light(pos=[0.3, 0, 2.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    world.worldbody.add_light(pos=[-1.5, 1.0, 2.0], dir=[0.6, -0.4, -0.7], diffuse=[0.35, 0.35, 0.35])
    xml = str(menagerie(spec.folder, root) / spec.xml)
    for side in sides:
        arm = mujoco.MjSpec.from_file(xml)
        y = 0.0 if len(sides) == 1 else (spacing / 2 if side == "left" else -spacing / 2)
        world.worldbody.add_frame(pos=[0, y, 0]).attach_body(arm.worldbody.first_body(), f"{side}/", "")
    import warnings

    with warnings.catch_warnings():  # the arms' own solver options differ from the scene's; only kinematics is used
        warnings.simplefilter("ignore")
        return world.compile()


def episode_meta(dataset: Path, episode: int) -> dict:
    """The row of meta/episodes for `episode`, from whichever file of meta/episodes holds it."""
    import pyarrow.parquet as pq

    for f in sorted((dataset / "meta" / "episodes").rglob("*.parquet")):
        rows = pq.read_table(f, filters=[("episode_index", "==", episode)]).to_pylist()
        if rows:
            return rows[0]
    raise SystemExit(f"{dataset}: no episode {episode}")


def render_episode(robot_ds: str | Path, episode: int, out: str | Path, size: int = 360,
                   seconds: float | None = None) -> Path:
    """Write `out` (mp4): the ego video of `episode` of the robot dataset `robot_ds` (written by
    robot_dataset.convert, which links the videos) beside its arms replaying it."""
    import av
    import mujoco
    import pyarrow.parquet as pq

    robot_ds, out = Path(robot_ds), Path(out)
    info = json.loads((robot_ds / "meta" / "info.json").read_text())
    meta = json.loads((robot_ds / "meta" / "robot.json").read_text())
    robot, sides, fps = meta["summary"]["robot"], meta["summary"]["hands"], float(info["fps"])
    spec = ROBOTS[robot]
    ep = episode_meta(robot_ds, episode)

    rows = []
    for f in sorted((robot_ds / "data").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "observation.robot.tool",
                                      "observation.robot.valid"], filters=[("episode_index", "==", episode)])
        rows.append(t)
    t = pa.concat_tables(rows).sort_by("frame_index")
    state = np.stack(t["observation.state"].to_numpy(zero_copy_only=False))
    tool = np.stack(t["observation.robot.tool"].to_numpy(zero_copy_only=False))
    valid = np.asarray(t["observation.robot.valid"].to_pylist(), np.float32).reshape(len(t), len(sides))
    n = len(state) if seconds is None else min(len(state), int(seconds * fps))

    key = "observation.images.ego"
    video = robot_ds / info["video_path"].format(video_key=key, chunk_index=ep[f"videos/{key}/chunk_index"],
                                                 file_index=ep[f"videos/{key}/file_index"])
    t0 = ep[f"videos/{key}/from_timestamp"]

    model = scene(robot, sides, meta.get("base_spacing", 0.6))
    data = mujoco.MjData(model)
    njoint = len(spec.joints)
    width = int(round(size * 16 / 9 / 2)) * 2
    renderer = mujoco.Renderer(model, size, width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.6 * spec.centre[0], 0.0, 0.9 * spec.centre[2])
    cam.distance = 1.75 * spec.scale  # behind the arms, looking forward and down like the wearer
    cam.azimuth, cam.elevation = 0.0, -40.0
    qadr = {s: [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}/{j}")] for j in spec.joints]
            for s in sides}
    gadr = {s: [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}/{j}")] for j in spec.gripper]
            for s in sides}
    base = {s: np.array([0.0, 0.0 if len(sides) == 1 else (meta["base_spacing"] / 2 if s == "left" else -meta["base_spacing"] / 2), 0.0])
            for s in sides}

    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video)) as inp, av.open(str(out), "w") as dst:
        vs = inp.streams.video[0]
        inp.seek(int(t0 / vs.time_base), stream=vs)
        stream = dst.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        stream.width, stream.height, stream.pix_fmt = width * 2, size, "yuv420p"
        stream.options = {"crf": "23"}
        i = 0
        for frame in inp.decode(vs):
            ts = float(frame.pts * vs.time_base)
            if ts < t0 - 0.5 / fps:
                continue
            if i >= n:
                break
            ego = np.asarray(frame.to_image().resize((width, size)))
            for k, s in enumerate(sides):
                block = state[i, k * (njoint + 1):(k + 1) * (njoint + 1)]
                data.qpos[qadr[s]] = block[:njoint]
                data.qpos[gadr[s]] = block[njoint]
            mujoco.mj_kinematics(model, data)
            renderer.update_scene(data, cam)
            for k, s in enumerate(sides):
                g = renderer.scene.geoms[renderer.scene.ngeom]
                colour = [0.2, 0.75, 0.35, 0.9] if valid[i, k] > 0 else [0.9, 0.25, 0.2, 0.9]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], tool[i, k * 10:k * 10 + 3] + base[s],
                                    np.eye(3).ravel(), np.array(colour, np.float32))
                renderer.scene.ngeom += 1
            sim = renderer.render()
            both = np.concatenate([ego, sim], axis=1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(both, format="rgb24")):
                dst.mux(packet)
            i += 1
        for packet in stream.encode():
            dst.mux(packet)
    renderer.close()
    return out

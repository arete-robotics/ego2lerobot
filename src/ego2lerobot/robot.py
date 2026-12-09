"""Retarget the wearer's hands to open robot arms (Franka Panda, UR5e, SO-101) by inverse kinematics.

Each hand becomes a parallel gripper. The tool centre follows the midpoint of the thumb and index tips, the gripper
opening follows their distance, the approach axis points from the wrist to that midpoint, and the closing axis runs
from the thumb tip to the index tip (the knuckle line when the two tips touch).

The camera frame is mapped to the robots with one fixed pose: the camera sits behind the robots looking down by
`pitch` degrees, and the median grasp point of the hands lands on the robots' work centre, scaled by the robot's
size. With two hands, two arms stand side by side and share that centre, so hands that meet in the middle make the
arms meet too.

Robot models come from MuJoCo Menagerie, fetched once at a pinned commit to ~/.cache/ego2lerobot/menagerie. They
keep their own licences: Apache 2.0 for the Panda and the SO-101, BSD 3-Clause for the UR5e.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
MENAGERIE_PATH = Path.home() / ".cache" / "ego2lerobot" / "menagerie"

WRIST, THUMB_MCP, THUMB_TIP, INDEX_MCP, INDEX_TIP = 0, 2, 4, 5, 8
CENTRE_CAM = np.array([0.01, 0.007, 0.24])  # median thumb–index midpoint in Egocentric-10K, camera frame, metres
SIDES = ("left", "right")


@dataclass(frozen=True)
class RobotSpec:
    """One arm. The tool frame is `frame` (a body or a site) turned by `axes` (columns: tool x, y, z in that frame) and
    moved by `tcp`; tool z is the approach axis and tool y the closing axis."""

    name: str
    folder: str
    xml: str
    joints: tuple[str, ...]
    frame: tuple[str, str]
    tcp: tuple[float, float, float]
    axes: tuple[tuple[float, ...], ...]
    gripper: tuple[str, ...]
    grip: tuple[float, float]  # gripper joint value when closed, when open
    centre: tuple[float, float, float]  # work centre in the base frame
    scale: float  # hand motion → tool motion
    spacing: float  # distance between the two bases when both hands are used
    tilt: float  # top-down grasps: approach tilt from straight down, degrees, leaning away from the base
    vmax: float  # joint speed limit, rad/s (Panda 2.175 for its slowest joints, UR5e 3.14, SO-101 servo about 4.7)
    licence: str = "Apache-2.0"


I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ROBOTS = {
    "franka": RobotSpec("franka", "franka_emika_panda", "panda.xml", tuple(f"joint{i}" for i in range(1, 8)),
                        ("body", "hand"), (0.0, 0.0, 0.1034), I3, ("finger_joint1", "finger_joint2"), (0.0, 0.04),
                        (0.5, 0.0, 0.3), 1.0, 0.6, tilt=0.0, vmax=2.175),
    "ur5e": RobotSpec("ur5e", "universal_robots_ur5e", "ur5e.xml",
                      ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                       "wrist_3_joint"), ("site", "attachment_site"), (0.0, 0.0, 0.15), I3, (), (0.0, 1.0),
                      (0.45, 0.0, 0.3), 1.0, 0.6, tilt=0.0, vmax=3.14, licence="BSD-3-Clause"),
    # gripperframe sits between the jaw tips; the jaws point along its +x (tool z) and close along its y.
    "so101": RobotSpec("so101", "robotstudio_so101", "so101.xml",
                       ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
                       ("site", "gripperframe"), (0.0, 0.0, 0.0), ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
                       ("gripper",), (0.0, 1.2), (0.22, 0.0, 0.1), 0.45, 0.3, tilt=45.0, vmax=4.7),
}


def menagerie(folder: str, root: Path = MENAGERIE_PATH) -> Path:
    """The Menagerie folder for one robot, fetched with a sparse git checkout at MENAGERIE_COMMIT."""
    path = root / folder
    if path.exists():
        return path
    root.parent.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True)  # noqa: E731
    if not (root / ".git").exists():
        run("clone", "--filter=blob:none", "--sparse", "--no-checkout", MENAGERIE_URL, str(root))
    have = subprocess.run(["git", "-C", str(root), "sparse-checkout", "list"], capture_output=True, text=True).stdout.split()
    run("-C", str(root), "sparse-checkout", "set", *sorted(set(have) | {folder}))
    run("-C", str(root), "checkout", "-q", MENAGERIE_COMMIT)
    return path


# ---------------------------------------------------------------- hand side: grasp frames from 3D keypoints


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-9, 1.0, n)


def grasp_frames(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tool centre (T, 3), tool axes (T, 3, 3) as columns x, y (closing), z (approach), and opening (T,) in metres,
    from 3D hand keypoints `kp` (T, 21, 3) in the camera frame.

    The closing axis runs from the thumb tip to the index tip. As the tips close in, it blends into the line from the
    thumb's base knuckle to the index knuckle, which points the same way but stays defined when the tips touch."""
    centre = (kp[:, THUMB_TIP] + kp[:, INDEX_TIP]) / 2
    opening = np.linalg.norm(kp[:, INDEX_TIP] - kp[:, THUMB_TIP], axis=1)
    z = unit(centre - kp[:, WRIST])
    w = np.clip((opening - 0.01) / 0.03, 0.0, 1.0)[:, None]
    closing = w * unit(kp[:, INDEX_TIP] - kp[:, THUMB_TIP]) + (1 - w) * unit(kp[:, INDEX_MCP] - kp[:, THUMB_MCP])
    y = unit(closing - (closing * z).sum(1, keepdims=True) * z)
    x = np.cross(y, z)
    return centre, np.stack([x, y, z], axis=2), opening


def continuous_roll(axes: np.ndarray, mask: np.ndarray) -> None:
    """A parallel gripper looks the same turned half a turn about its approach axis. Flip the closing axis (in place)
    wherever that keeps it closer to the previous frame's, so the wrist never spins half a turn between frames."""
    prev = None
    for t in np.flatnonzero(mask):
        if prev is not None and axes[t, :, 1] @ prev < 0:
            axes[t, :, :2] *= -1
        prev = axes[t, :, 1]


def orthonormal(axes: np.ndarray) -> np.ndarray:
    """Nearest rotation to each (3, 3) in `axes`, keeping the approach column first."""
    z = unit(axes[..., :, 2])
    y = unit(axes[..., :, 1] - (axes[..., :, 1] * z).sum(-1, keepdims=True) * z)
    return np.stack([np.cross(y, z), y, z], axis=-1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True in `mask`."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def reject_outliers(centre: np.ndarray, ok: np.ndarray, window: int = 9, depth: float = 0.3, jump: float = 0.15) -> np.ndarray:
    """Drop frames whose depth is more than `depth` (relative) off the local median, and single-frame jumps of more
    than `jump` metres that come straight back. Monocular hand depth comes from an average hand size, so one bad
    frame can move the hand by tens of centimetres."""
    ok = ok.copy()
    idx = np.flatnonzero(ok)
    if len(idx) < 3:
        return ok
    z = centre[idx, 2]
    h = window // 2
    med = np.array([np.median(z[max(0, i - h):i + h + 1]) for i in range(len(z))])
    ok[idx[np.abs(z - med) > depth * med + 0.02]] = False
    idx = np.flatnonzero(ok)
    if len(idx) >= 3:
        c = centre[idx]
        out = np.linalg.norm(c[1:-1] - c[:-2], axis=1) > jump
        back = np.linalg.norm(c[1:-1] - c[2:], axis=1) > jump
        ok[idx[1:-1][out & back]] = False
    return ok


def fill_gaps(values: list[np.ndarray], ok: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate each array in `values` (in place) across gaps of at most `max_gap` frames between
    tracked frames. Returns the mask of frames that now hold a value."""
    filled = ok.copy()
    idx = np.flatnonzero(ok)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            w = (np.arange(a + 1, b) - a) / (b - a)
            for v in values:
                v[a + 1:b] = v[a] + (v[b] - v[a]) * w.reshape(-1, *([1] * (v.ndim - 1)))
            filled[a + 1:b] = True
    return filled


def smooth(values: list[np.ndarray], mask: np.ndarray, sigma: float) -> None:
    """Gaussian smoothing in time (in place), inside each run of `mask` only."""
    if sigma <= 0:
        return
    h = int(np.ceil(2.5 * sigma))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    for a, b in runs(mask):
        n = b - a
        if n < 3:
            continue
        conv = lambda x: np.convolve(x, k)[h:h + n]  # noqa: E731  (centred, also for runs shorter than k)
        w = conv(np.ones(n))
        for v in values:
            seg = v[a:b].reshape(n, -1)
            out = np.stack([conv(seg[:, j]) for j in range(seg.shape[1])], 1) / w[:, None]
            v[a:b] = out.reshape(v[a:b].shape)


@dataclass
class HandPath:
    """One hand over one episode, in the camera frame. `tracked`: seen and kept; `held`: has a value (tracked, or
    inside a short gap)."""

    centre: np.ndarray
    axes: np.ndarray
    opening: np.ndarray
    tracked: np.ndarray
    held: np.ndarray


def hand_path(kp: np.ndarray, valid: np.ndarray, fps: float, max_gap_s: float = 0.5, sigma_s: float = 0.07) -> HandPath:
    centre, axes, opening = grasp_frames(kp)
    tracked = reject_outliers(centre, valid > 0)
    held = fill_gaps([centre, axes, opening], tracked, max(1, round(max_gap_s * fps)))
    smooth([centre, axes, opening], held, sigma_s * fps)
    axes[held] = orthonormal(axes[held])
    return HandPath(centre, axes, opening, tracked, held)


# ---------------------------------------------------------------- robot side: placement and inverse kinematics


def camera_to_robot(pitch_deg: float) -> np.ndarray:
    """Rotation from the camera frame (x right, y down, z forward) to a robot world frame (x forward, y left, z up)
    for a camera that looks down by `pitch_deg`."""
    level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    t = np.radians(pitch_deg)
    pitch = np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])
    return pitch @ level


def bases(spec: RobotSpec, sides: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Base position of each arm in the robot world frame (left arm on +y)."""
    if len(sides) == 1:
        return {sides[0]: np.zeros(3)}
    return {"left": np.array([0.0, spec.spacing / 2, 0.0]), "right": np.array([0.0, -spec.spacing / 2, 0.0])}


class Arm:
    """A Menagerie arm with a damped-least-squares IK on its arm joints."""

    def __init__(self, spec: RobotSpec, root: Path = MENAGERIE_PATH):
        import mujoco

        self.mj, self.spec = mujoco, spec
        self.model = mujoco.MjModel.from_xml_path(str(menagerie(spec.folder, root) / spec.xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in spec.joints]
        self.qadr = np.array([m.jnt_qposadr[i] for i in ids])
        self.dadr = np.array([m.jnt_dofadr[i] for i in ids])
        self.lo, self.hi = m.jnt_range[ids].T.copy()
        self.gadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in spec.gripper], int)
        kind, name = spec.frame
        if kind == "site":
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
            self.body = int(m.site_bodyid[sid])
            local_r = np.zeros(9)
            mujoco.mju_quat2Mat(local_r, m.site_quat[sid])
            local_r = local_r.reshape(3, 3)
            local_p = m.site_pos[sid].copy()
        else:
            self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            local_r, local_p = np.eye(3), np.zeros(3)
        self.tool_r = local_r @ np.array(spec.axes).T  # body frame → tool frame (the tuples are the columns)
        self.tool_p = local_p + local_r @ np.array(spec.tcp)
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        q0 = m.key_qpos[0][self.qadr] if m.nkey else np.zeros(len(ids))
        self.home = np.clip(q0, self.lo, self.hi)
        # Home: the tool at the work centre pointing down (top-down grasp), wrist roll left where the model's own
        # rest pose has it, mid-range, so the wrist can turn either way.
        rot = topdown(np.array(spec.centre)[None], np.array([np.pi / 2]), spec.tilt)[0]
        self.home, *_ = self.solve(np.array(spec.centre), rot, self.home, iters=400, mode="approach")

    @property
    def dof(self) -> int:
        return len(self.home)

    def tool(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tool position and rotation (columns x, y, z) in the base frame for arm joints `q`."""
        d = self.data
        d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.model, d)
        r = d.xmat[self.body].reshape(3, 3)
        return d.xpos[self.body] + r @ self.tool_p, r @ self.tool_r

    def solve(self, pos: np.ndarray, rot: np.ndarray, q: np.ndarray, iters: int = 40, rot_weight: float = 0.3,
              damping: float = 0.05, posture: float = 0.05, max_step: float | None = None,
              mode: str = "full") -> tuple[np.ndarray, float, float]:
        """Joints that put the tool at `pos` with rotation `rot`, starting from `q`. `max_step` caps how far each
        joint may move from `q` (one frame at the speed limit). `mode`: "full" matches the whole rotation, "approach"
        only the approach axis. Position comes first: when it is still off by more than 1 cm, a second pass weighs
        orientation less. Returns (q, position error in metres, orientation error in radians, of the whole rotation
        in "full" mode, of the approach axis otherwise)."""
        start = np.clip(q.astype(np.float64), self.lo, self.hi)
        lo, hi = self.lo, self.hi
        if max_step is not None:
            lo, hi = np.maximum(lo, start - max_step), np.minimum(hi, start + max_step)
        q = start.copy()
        n = len(q)
        for weight in (rot_weight, 0.05):
            for _ in range(iters):
                p, r = self.tool(q)
                ep = pos - p
                er = 0.5 * np.cross(r, rot, axis=0).sum(1) if mode == "full" else np.cross(r[:, 2], rot[:, 2])
                if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                    break
                self.mj.mj_comPos(self.model, self.data)
                self.mj.mj_jac(self.model, self.data, self.jacp, self.jacr, p, self.body)
                jac = np.vstack([self.jacp[:, self.dadr], weight * self.jacr[:, self.dadr]])
                jjt = jac @ jac.T + damping ** 2 * np.eye(6)
                dq = jac.T @ np.linalg.solve(jjt, np.concatenate([ep, weight * er]))
                if posture > 0:
                    pinv = jac.T @ np.linalg.solve(jjt, np.eye(6))
                    dq += (np.eye(n) - pinv @ jac) @ (posture * (self.home - q))
                step = np.linalg.norm(dq)
                if step > 0.3:
                    dq *= 0.3 / step
                q = np.clip(q + dq, lo, hi)
            if np.linalg.norm(pos - self.tool(q)[0]) < 0.01 or weight == 0.05:
                break
        p, r = self.tool(q)
        c = (np.trace(rot @ r.T) - 1) / 2 if mode == "full" else r[:, 2] @ rot[:, 2]
        return q, float(np.linalg.norm(pos - p)), float(np.arccos(np.clip(c, -1.0, 1.0)))

    def gripper(self, opening: np.ndarray, closed: float = 0.015, wide: float = 0.07) -> np.ndarray:
        """Gripper joint value from the thumb–index distance (metres): `closed` or less shuts it, `wide` opens it."""
        g = np.clip((opening - closed) / (wide - closed), 0.0, 1.0)
        a, b = self.spec.grip
        return a + (b - a) * g


def grasp_yaw(hand_axes: np.ndarray, held: np.ndarray, fps: float, sigma_s: float = 0.15) -> np.ndarray:
    """Yaw (T,) of the closing axis about the vertical, radians, in the robot frame.

    A parallel gripper is the same turned half a turn, so the yaw is smoothed as a doubled angle, weighted by how
    level the hand's closing axis is: a closing axis that points up or down says little about the yaw, and its
    neighbours decide."""
    c = hand_axes[:, :, 1]
    w = np.linalg.norm(c[:, :2], axis=1)
    yaw2 = 2 * np.arctan2(c[:, 1], c[:, 0])
    v = np.column_stack([w * np.cos(yaw2), w * np.sin(yaw2)])
    v[~held] = 0
    smooth([v], held, sigma_s * fps)
    out = 0.5 * np.arctan2(v[:, 1], v[:, 0])
    out[np.linalg.norm(v, axis=1) < 1e-6] = np.pi / 2  # no level closing axis anywhere near: close along the robot's y
    return out


def topdown(pos: np.ndarray, yaw: np.ndarray, tilt: float) -> np.ndarray:
    """Top-down grasp rotations (T, 3, 3): the approach axis points down, leaning `tilt` degrees away from the base,
    and the closing axis lies along `yaw` (radians about the vertical), turned into the plane across the approach."""
    t = np.radians(tilt)
    radial = unit(pos * np.array([1.0, 1.0, 0.0]))
    z = unit(np.sin(t) * radial + np.cos(t) * np.array([0.0, 0.0, -1.0]))
    c = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
    y = unit(c - (c * z).sum(1, keepdims=True) * z)
    return np.stack([np.cross(y, z), y, z], axis=2)


@dataclass
class ArmPath:
    q: np.ndarray  # (T, n) arm joints
    grip: np.ndarray  # (T,) gripper joint (0..1 opening for arms without a gripper model)
    tool: np.ndarray  # (T, 10) target in the base frame: position, tool x and y axes, opening (TOOL_NAMES)
    valid: np.ndarray  # (T,) hand held and the target reached
    pos_err: np.ndarray  # (T,) metres, NaN where the hand is not held
    rot_err: np.ndarray  # (T,) radians, NaN where the hand is not held


TOOL_NAMES = ("x", "y", "z", "r1x", "r1y", "r1z", "r2x", "r2y", "r2z", "opening")
ORIENTATIONS = ("topdown", "hand")


def retarget_hand(arm: Arm, path: HandPath, base: np.ndarray, pitch: float, fps: float,
                  orientation: str = "topdown", reach: float = 0.02, turn: float = np.radians(35)) -> ArmPath:
    """Joint trajectory for one hand.

    The arm starts in the pose of the first frame with a hand, so it never has to travel there. After that every
    joint moves at most `vmax` per second: where the hand jumps, the arm follows as fast as it may and those frames
    are marked invalid until it catches up. Frames without a hand keep the last pose (the arm waits). Valid frames
    have the hand held, the tool within `reach` metres and `turn` radians of the target."""
    spec = arm.spec
    rot = camera_to_robot(pitch)
    pos = np.array(spec.centre) + spec.scale * (path.centre - CENTRE_CAM) @ rot.T - base
    hand_axes = np.einsum("ij,tjk->tik", rot, path.axes)
    target = topdown(pos, grasp_yaw(hand_axes, path.held, fps), spec.tilt) if orientation == "topdown" else hand_axes
    mode = "full" if orientation == "topdown" or arm.dof >= 6 else "approach"
    held = np.flatnonzero(path.held)
    T = len(pos)
    q = np.tile(arm.home, (T, 1))
    tool = np.zeros((T, 10))
    pe, re = np.full(T, np.nan), np.full(T, np.nan)
    if len(held):
        # A parallel gripper is the same turned half a turn about its approach axis: start with the closing axis on
        # the side nearer the home pose, then keep it on the side nearer the frame before.
        if target[held[0], :, 1] @ arm.tool(arm.home)[1][:, 1] < 0:
            target[held[0], :, :2] *= -1
        continuous_roll(target, path.held)
        current, *_ = arm.solve(pos[held[0]], target[held[0]], arm.home, iters=400, mode=mode)
        max_step = spec.vmax / fps
        for t in range(held[0], T):
            if path.held[t]:
                current, pe[t], re[t] = arm.solve(pos[t], target[t], current, max_step=max_step, mode=mode)
                tool[t] = np.concatenate([pos[t], target[t][:, 0], target[t][:, 1], [path.opening[t]]])
            else:
                tool[t] = tool[t - 1]
            q[t] = current
        q[:held[0]] = q[held[0]]
        tool[:held[0]] = tool[held[0]]
    opening = path.opening.copy()
    for t in range(T):  # the gripper waits too
        if not path.held[t]:
            opening[t] = opening[t - 1] if t else (path.opening[held[0]] if len(held) else 0.07)
    if len(held):
        opening[:held[0]] = path.opening[held[0]]
    valid = path.held & (np.nan_to_num(pe, nan=1.0) < reach) & (np.nan_to_num(re, nan=9.0) < turn)
    return ArmPath(q, arm.gripper(opening), tool, valid, pe, re)


def retarget_episode(arms: dict[str, Arm], kp3d: np.ndarray, hand_valid: np.ndarray, fps: float, pitch: float = 45.0,
                     sides: tuple[str, ...] = SIDES, orientation: str = "topdown") -> dict[str, ArmPath]:
    """`kp3d` (T, 2, 21, 3) and `hand_valid` (T, 2) as written by ego2lerobot (index 0 left, 1 right)."""
    out = {}
    for side in sides:
        s = SIDES.index(side)
        arm = arms[side]
        path = hand_path(kp3d[:, s].astype(np.float64), hand_valid[:, s], fps)
        out[side] = retarget_hand(arm, path, bases(arm.spec, sides)[side], pitch, fps, orientation)
    return out


def quality(paths: list[ArmPath], fps: float) -> dict:
    """Summary over episodes: share of frames with a reached target, position and orientation error on held
    frames, and the fastest joint speed."""
    held = np.concatenate([~np.isnan(p.pos_err) for p in paths])
    valid = np.concatenate([p.valid for p in paths])
    pe = np.concatenate([p.pos_err for p in paths])
    re = np.concatenate([p.rot_err for p in paths])
    speed = np.concatenate([np.abs(np.diff(p.q, axis=0)).max(1) * fps for p in paths if len(p.q) > 1] or [np.zeros(1)])
    return {
        "frames": int(len(valid)),
        "held": round(float(held.mean()), 3),
        "reached": round(float(valid.mean()), 3),
        "reached_of_held": round(float(valid.sum() / max(1, held.sum())), 3),
        "pos_err_mm_median": round(float(np.nanmedian(pe) * 1000), 1) if held.any() else None,
        "pos_err_mm_p95": round(float(np.nanpercentile(pe, 95) * 1000), 1) if held.any() else None,
        "rot_err_deg_median": round(float(np.degrees(np.nanmedian(re))), 1) if held.any() else None,
        "rot_err_deg_p95": round(float(np.degrees(np.nanpercentile(re, 95))), 1) if held.any() else None,
        "joint_speed_rad_s_p99": round(float(np.percentile(speed, 99)), 2),
    }

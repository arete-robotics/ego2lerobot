import json

import numpy as np
import pytest

from ego2lerobot import robot as R

mujoco = pytest.importorskip("mujoco")


def have_models():
    return all((R.MENAGERIE_PATH / spec.folder).exists() for spec in R.ROBOTS.values())


needs_models = pytest.mark.skipif(not have_models(), reason="Menagerie models not fetched (ego2lerobot robot fetches them)")


def hand(centre, closing, opening=0.05, approach=(0.0, 0.0, 1.0)):
    """21 camera-frame keypoints with the given grasp point, closing direction and thumb–index distance."""
    kp = np.zeros((21, 3))
    a, c = np.array(approach, float), np.array(closing, float)
    kp[:] = centre - 0.1 * a
    kp[R.THUMB_TIP] = centre - c * opening / 2
    kp[R.INDEX_TIP] = centre + c * opening / 2
    kp[R.THUMB_MCP] = centre - 0.06 * a - 0.03 * c
    kp[R.INDEX_MCP] = centre - 0.06 * a + 0.03 * c
    return kp


def test_grasp_frames_axes():
    kp = hand(np.array([0.0, 0.0, 0.3]), (1.0, 0.0, 0.0))[None]
    centre, axes, opening = R.grasp_frames(kp)
    np.testing.assert_allclose(centre[0], [0.0, 0.0, 0.3], atol=1e-9)
    np.testing.assert_allclose(opening[0], 0.05, atol=1e-9)
    np.testing.assert_allclose(axes[0][:, 2], [0.0, 0.0, 1.0], atol=1e-9)  # approach: wrist → fingertips
    np.testing.assert_allclose(axes[0][:, 1], [1.0, 0.0, 0.0], atol=1e-9)  # closing: thumb → index
    np.testing.assert_allclose(axes[0].T @ axes[0], np.eye(3), atol=1e-9)
    assert np.linalg.det(axes[0]) > 0


def test_grasp_yaw_ignores_half_turns():
    """A closing axis that flips end for end (the same parallel grip) must not spin the wrist."""
    T = 30
    axes = np.tile(np.eye(3), (T, 1, 1))
    axes[::2, :, 1] *= -1
    yaw = R.grasp_yaw(axes, np.ones(T, bool), fps=15.0)
    doubled = np.exp(2j * yaw)  # the grip direction, blind to half turns
    np.testing.assert_allclose(doubled, doubled[0], atol=1e-6)


def test_reject_outliers_drops_depth_spike():
    centre = np.tile([0.0, 0.0, 0.3], (20, 1))
    centre[10, 2] = 0.6
    ok = R.reject_outliers(centre, np.ones(20, bool))
    assert not ok[10] and ok[[0, 9, 11, 19]].all()


def test_fill_gaps_interpolates_short_gaps_only():
    v = np.arange(20, dtype=float)[:, None].repeat(3, 1)
    ok = np.ones(20, bool)
    ok[5:8] = False  # 3 frames
    ok[12:19] = False  # 7 frames
    v[~ok] = 0
    held = R.fill_gaps([v], ok, max_gap=4)
    np.testing.assert_allclose(v[5:8, 0], [5, 6, 7])
    assert held[5:8].all() and not held[12:19].any()


@needs_models
@pytest.mark.parametrize("name", list(R.ROBOTS))
def test_ik_reaches_poses_it_can_reach(name):
    arm = R.Arm(R.ROBOTS[name])
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = np.clip(arm.home + rng.normal(scale=0.3, size=arm.dof), arm.lo, arm.hi)
        pos, rot = arm.tool(q)
        _, pe, re = arm.solve(pos, rot, arm.home, iters=200)
        assert pe < 0.006 and re < np.radians(2)


@needs_models
def test_retarget_follows_a_hand_within_speed_limits():
    spec = R.ROBOTS["franka"]
    arm = R.Arm(spec)
    T, fps = 60, 15.0
    s = np.linspace(0, 1, T)
    kp = np.stack([hand(R.CENTRE_CAM + np.array([0.1 * s[t] - 0.05, 0.0, 0.05 * np.sin(4 * s[t])]),
                        (np.cos(s[t]), 0.0, np.sin(s[t])), 0.02 + 0.05 * s[t]) for t in range(T)])
    path = R.hand_path(kp, np.ones(T), fps)
    out = R.retarget_hand(arm, path, np.zeros(3), 45.0, fps)
    assert out.valid.mean() > 0.95
    assert np.abs(np.diff(out.q, axis=0)).max() * fps <= spec.vmax + 1e-6
    assert out.grip[-1] > out.grip[0]  # the hand opens, so does the gripper


@needs_models
def test_convert_writes_lerobot_columns(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from ego2lerobot.robot_dataset import convert

    T = 40
    kp = np.stack([hand(R.CENTRE_CAM + [0.002 * t, 0, 0], (1.0, 0, 0)) for t in range(T)])
    both = np.stack([kp + [-0.05, 0, 0], kp + [0.05, 0, 0]], 1).reshape(T, -1).astype(np.float32)
    src = tmp_path / "src"
    (src / "data" / "chunk-000").mkdir(parents=True)
    (src / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    vec = lambda a: pa.array(list(a), type=pa.list_(pa.float32(), a.shape[1]))  # noqa: E731
    pq.write_table(pa.table({"observation.hands.kp3d": vec(both), "observation.hands.valid": vec(np.ones((T, 2), np.float32)),
                             "action": vec(np.zeros((T, 20), np.float32)), "frame_index": np.arange(T),
                             "episode_index": np.zeros(T, np.int64), "index": np.arange(T)}),
                   src / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"episode_index": [0], "length": [T], "stats/action/mean": [[0.0] * 20]}),
                   src / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    feats = {"action": {"dtype": "float32", "shape": [20]}}
    (src / "meta" / "info.json").write_text(json.dumps({"fps": 15, "features": feats, "robot_type": "human_hands"}))
    (src / "meta" / "stats.json").write_text(json.dumps({"action": {}}))

    out = tmp_path / "out"
    summary = convert(src, out, robot="franka")
    t = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet")
    state = np.stack(t["observation.state"].to_numpy(zero_copy_only=False))
    action = np.stack(t["action"].to_numpy(zero_copy_only=False))
    assert state.shape == (T, 16) and action.shape == (T, 16)
    np.testing.assert_allclose(action[:-1], state[1:])
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["robot_type"] == "bi_franka" and info["features"]["observation.state"]["names"][0] == "left_joint1"
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert set(stats) >= {"observation.state", "action", "observation.robot.tool", "observation.robot.valid"}
    ep = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert "stats/observation.state/mean" in ep.column_names and "stats/action/mean" in ep.column_names
    assert summary["reached_of_held"] > 0.9

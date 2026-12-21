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


@pytest.fixture(scope="module")
def hands_dataset(tmp_path_factory):
    """A dataset written by `run`: two 8 s clips with a cached hand track each, cut into 2 s episodes (8 in all)."""
    pytest.importorskip("lerobot")
    import av

    from ego2lerobot.cli import main
    from test_steps import track_with

    root = tmp_path_factory.mktemp("robot")
    source, cache = root / "source", root / "ds_cache"
    source.mkdir()
    cache.mkdir()
    for name in ("a", "b"):
        with av.open(str(source / f"{name}.mp4"), "w") as c:
            s = c.add_stream("mpeg4", rate=30)
            s.width, s.height, s.pix_fmt = 160, 80, "yuv420p"
            for i in range(240):
                for p in s.encode(av.VideoFrame.from_ndarray(np.full((80, 160, 3), i, np.uint8), format="rgb24")):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)
        track_with([0.8] * 45 + [0.2] * 75 + [0.8] * 60 + [0.2] * 60, width=160, height=80, centre=(80.0, 40.0),
                   spread=5.0).save(cache / f"{name}.hands.npz")
    out = root / "ds"
    main(["run", str(source / "a.mp4"), str(source / "b.mp4"), "--out", str(out), "--cache", str(cache), "--hfov", "90",
          "--width", "64", "--segment", "fixed", "--min-seconds", "1", "--max-seconds", "2"])
    return out


def load(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset("local/ego2lerobot", root=root)


@needs_models
def test_convert_writes_lerobot_columns(hands_dataset, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from ego2lerobot.robot_dataset import convert

    out = tmp_path / "franka"
    summary = convert(hands_dataset, out, robot="franka")
    t = pq.read_table(sorted((out / "data").rglob("*.parquet"))[0])
    state = np.stack(t["observation.state"].to_numpy(zero_copy_only=False))
    action = np.stack(t["action"].to_numpy(zero_copy_only=False))
    ep = t["episode_index"].to_numpy()
    assert state.shape == (240, 16) and action.shape == (240, 16)
    same = ep[:-1] == ep[1:]
    np.testing.assert_allclose(action[:-1][same], state[1:][same])
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["robot_type"] == "bi_franka" and info["features"]["observation.state"]["names"][0] == "left_joint1"
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert stats["observation.state"]["count"] == [240] and len(stats["observation.state"]["q99"]) == 16
    from test_stats import assert_quantiles_over_frames
    assert_quantiles_over_frames(out, min_features=10)  # quantiles over all frames, every column
    ep_meta = pq.read_table(sorted((out / "meta" / "episodes").rglob("*.parquet"))[0])
    assert "stats/observation.state/q50" in ep_meta.column_names and "stats/action/mean" in ep_meta.column_names
    assert pq.ParquetFile(sorted((out / "data").rglob("*.parquet"))[0]).metadata.num_row_groups == 8  # one per episode
    item = load(out)[0]
    assert item["observation.robot.valid"].shape == (2,) and item["observation.images.ego"].shape == (3, 32, 64)
    assert summary["episodes"] == 8


@needs_models
@pytest.mark.parametrize("side", ["left", "right"])
def test_a_one_arm_dataset_loads_in_lerobot(hands_dataset, tmp_path, side):
    """observation.robot.valid has shape [1]: LeRobot stores and reads such a feature as a plain value."""
    from ego2lerobot.robot_dataset import convert

    out = tmp_path / side
    convert(hands_dataset, out, robot="so101", hands=side)
    ds = load(out)
    item = ds[len(ds) - 1]
    assert item["observation.robot.valid"].shape == () and item["observation.state"].shape == (6,)
    assert json.loads((out / "meta" / "info.json").read_text())["features"]["observation.robot.valid"]["names"] == [side]


@needs_models
def test_some_episodes_make_a_complete_dataset_numbered_from_zero(hands_dataset, tmp_path):
    from ego2lerobot.cli import main

    out = tmp_path / "two"
    main(["robot", str(hands_dataset), "--out", str(out), "--episodes", "6", "5", "--render", "6"])
    ds = load(out)
    assert ds.meta.total_episodes == 2 and len(ds) == 60
    assert [int(ds[i]["episode_index"]) for i in (0, 59)] == [0, 1] and [int(ds[i]["index"]) for i in (0, 59)] == [0, 59]
    from test_stats import assert_quantiles_over_frames
    # delete_episodes averages quantiles too. It also keeps min, max and mean of episode_index and index from before
    # the renumbering (LeRobot 0.7.1); ego2lerobot leaves those as LeRobot wrote them
    assert_quantiles_over_frames(out, min_features=10, stale=("episode_index", "index"))
    assert ds[59]["observation.images.ego"].shape == (3, 32, 64)  # its videos are there
    assert json.loads((out / "meta" / "info.json").read_text())["splits"] == {"train": "0:2"}
    assert json.loads((out / "meta" / "robot.json").read_text())["source_episodes"] == [5, 6]
    info = json.loads((out / "meta" / "episodes_info.json").read_text())
    assert [(e["episode_index"], e["source_episode_index"]) for e in info] == [(0, 5), (1, 6)]
    assert (tmp_path / "two_replay" / "6.mp4").stat().st_size > 0  # --render takes the source dataset's number


@needs_models
@pytest.mark.parametrize("extra", [["--out", "SRC"], ["--out", "OUT", "--episodes", "99"],
                                   ["--out", "OUT", "--episodes", "1", "--render", "2"]])
def test_robot_refuses_before_writing_anything(hands_dataset, tmp_path, extra):
    from ego2lerobot.cli import main

    args = [{"SRC": str(hands_dataset), "OUT": str(tmp_path / "out")}.get(a, a) for a in extra]
    with pytest.raises(SystemExit):
        main(["robot", str(hands_dataset), *args])
    assert (hands_dataset / "meta" / "info.json").exists() and not (tmp_path / "out").exists()

"""meta/stats.json quantiles are taken over all frames, not averaged over episodes."""
import json

import numpy as np
import pytest

from ego2lerobot.stats import NUMERIC, QUANTILES, fix_quantiles, frame_quantiles

KEEP = ("min", "max", "mean", "std", "count")


def uneven_episodes():
    """Four episodes of 3, 7, 250 and 40 frames with different distributions; the third hand is absent (zeros) in
    the last two, as an undetected hand is in a run dataset."""
    rng = np.random.default_rng(0)
    eps = [rng.uniform(0, 1, (3, 3)), rng.normal(5, 2, (7, 3)), rng.normal(-1, 0.1, (250, 3)),
           rng.exponential(1.0, (40, 3))]
    eps[2][:, 2] = 0.0
    eps[3][:, 2] = 0.0
    return [e.astype(np.float32) for e in eps]


def write_tiny(root, episodes, stats):
    """A LeRobot v3 layout with what fix_quantiles reads: info.json, stats.json and one data file."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    x = np.concatenate(episodes)
    ep = np.concatenate([np.full(len(e), i) for i, e in enumerate(episodes)])
    table = pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(x.ravel(), pa.float32()), 3),
        "episode_index": pa.array(ep, pa.int64()),
        "task": pa.array(["t"] * len(x)),
    })
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({"features": {
        "observation.images.ego": {"dtype": "video", "shape": [4, 4, 3]},
        "observation.state": {"dtype": "float32", "shape": [3], "names": ["a", "b", "c"]},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "task": {"dtype": "string", "shape": [1], "names": None}}}))
    (root / "meta" / "stats.json").write_text(json.dumps(stats))
    return x, ep


def lerobot_stats(episodes, combine="lerobot"):
    """stats.json as LeRobot writes it: per-episode statistics, then aggregate_stats (0.7: lowest and highest of the
    episodes' quantiles). With combine="average", the quantiles are the episodes' averaged by length, as 0.4 to 0.6
    wrote them (the published 1.0 sample datasets)."""
    pytest.importorskip("lerobot")
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats

    features = {"observation.state": {"dtype": "float32", "shape": (3,), "names": None},
                "episode_index": {"dtype": "int64", "shape": (1,), "names": None}}
    per = [compute_episode_stats({"observation.state": e, "episode_index": np.full((len(e), 1), i, np.int64)}, features)
           for i, e in enumerate(episodes)]
    overall = aggregate_stats(per)
    if combine == "average":
        n = np.array([len(e) for e in episodes], float)
        for k in overall:
            for name, _ in QUANTILES:
                overall[k][name] = sum(p[k][name] * w for p, w in zip(per, n)) / n.sum()
    stats = {k: {s: np.asarray(v).tolist() for s, v in d.items()} for k, d in overall.items()}
    stats["observation.images.ego"] = {"min": [[[0.0]]] * 3, "max": [[[1.0]]] * 3, "q01": [[[0.1]]] * 3}
    return stats


def assert_quantiles_over_frames(root, min_features=1, stale=()):
    """Every numeric column of the dataset at `root`: q01..q99 in meta/stats.json are numpy's over all frames, and
    min, max and mean agree with the frames too, except for the columns in `stale`. Used by the run, robot, stereo and
    relabel tests."""
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    stats = json.loads((root / "meta" / "stats.json").read_text())
    files = sorted(root.glob("data/*/*.parquet"))
    tables = [pq.read_table(f) for f in files]
    checked = 0
    for key, feature in info["features"].items():
        if feature["dtype"] not in NUMERIC or key not in tables[0].column_names or key not in stats:
            continue
        x = np.concatenate([np.asarray(t.column(key).to_pylist(), np.float64).reshape(t.num_rows, -1) for t in tables])
        for name, level in QUANTILES:
            np.testing.assert_allclose(np.ravel(stats[key][name]), np.quantile(x, level, axis=0), rtol=0, atol=1e-6,
                                       err_msg=f"{key} {name}")
        checked += 1
        if key in stale:
            continue
        np.testing.assert_allclose(np.ravel(stats[key]["min"]), x.min(0), rtol=0, atol=1e-6, err_msg=f"{key} min")
        np.testing.assert_allclose(np.ravel(stats[key]["max"]), x.max(0), rtol=0, atol=1e-6, err_msg=f"{key} max")
        np.testing.assert_allclose(np.ravel(stats[key]["mean"]), x.mean(0), rtol=0, atol=1e-5, err_msg=f"{key} mean")
    assert checked >= min_features
    return checked


def test_frame_quantiles_are_numpys_over_all_frames():
    x = np.concatenate(uneven_episodes())
    q = frame_quantiles(x)
    assert list(q) == [name for name, _ in QUANTILES]
    for name, level in QUANTILES:
        np.testing.assert_array_equal(q[name], np.quantile(x.astype(np.float64), level, axis=0))
    assert frame_quantiles(np.arange(101))["q50"].tolist() == [50.0]  # one value per frame


@pytest.mark.parametrize("combine", ["lerobot", "average"])
def test_lerobots_quantiles_are_replaced_and_nothing_else_changes(tmp_path, combine):
    episodes = uneven_episodes()
    before = lerobot_stats(episodes, combine)
    x, ep = write_tiny(tmp_path, episodes, before)
    true = {name: np.quantile(x.astype(np.float64), level, axis=0) for name, level in QUANTILES}
    # the bug this fixes: the q99 LeRobot combines from the episodes is far from the data's own
    assert np.abs(np.asarray(before["observation.state"]["q99"]) - true["q99"]).max() > 0.5

    assert fix_quantiles(tmp_path) == ["observation.state", "episode_index"]
    after = json.loads((tmp_path / "meta" / "stats.json").read_text())
    for name, _ in QUANTILES:
        np.testing.assert_allclose(after["observation.state"][name], true[name], rtol=0, atol=1e-12)
        np.testing.assert_allclose(after["episode_index"][name], np.quantile(ep, dict(QUANTILES)[name], keepdims=True),
                                   rtol=0, atol=1e-12)
        assert np.asarray(after["episode_index"][name]).shape == np.asarray(before["episode_index"]["min"]).shape
    for key in ("observation.state", "episode_index"):
        for s in KEEP:
            assert after[key][s] == before[key][s], (key, s)
    assert after["observation.images.ego"] == before["observation.images.ego"]  # videos keep LeRobot's statistics
    assert "task" not in after


def test_zero_filled_frames_count_like_the_other_statistics(tmp_path):
    """An absent hand stores zeros; the quantiles include them, as min, max, mean and std do."""
    episodes = uneven_episodes()
    write_tiny(tmp_path, episodes, lerobot_stats(episodes))
    fix_quantiles(tmp_path)
    after = json.loads((tmp_path / "meta" / "stats.json").read_text())["observation.state"]
    c = np.concatenate(episodes)[:, 2]
    assert (c == 0).mean() > 0.9 and after["q50"][2] == 0.0 and after["min"][2] == min(0.0, float(c.min()))
    assert ((c >= after["q01"][2]) & (c <= after["q99"][2])).mean() >= 0.98


def test_a_dataset_without_statistics_is_left_alone(tmp_path):
    (tmp_path / "meta").mkdir()
    assert fix_quantiles(tmp_path) == []


def test_run_writes_quantiles_over_all_frames(tmp_path):
    """End to end: `run` on two cached clips; every numeric column's q01..q99 equal numpy's over all frames."""
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("lerobot")
    import av

    from ego2lerobot.cli import main
    from test_steps import track_with

    source, cache = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    cache.mkdir()
    # clip a: hand seen throughout; clip b: hand gone for most of it, so its columns are mostly zeros
    for name, scores in (("a", [0.8] * 240), ("b", [0.8] * 45 + [0.0] * 150 + [0.8] * 45)):
        with av.open(str(source / f"{name}.mp4"), "w") as c:
            s = c.add_stream("mpeg4", rate=30)
            s.width, s.height, s.pix_fmt = 160, 80, "yuv420p"
            for i in range(240):
                for p in s.encode(av.VideoFrame.from_ndarray(np.full((80, 160, 3), i, np.uint8), format="rgb24")):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)
        track_with(scores, width=160, height=80, centre=(80.0, 40.0), spread=5.0).save(cache / f"{name}.hands.npz")
    out = tmp_path / "ds"
    main(["run", str(source / "a.mp4"), str(source / "b.mp4"), "--out", str(out), "--cache", str(cache), "--hfov", "90",
          "--width", "64", "--segment", "fixed", "--min-seconds", "1", "--max-seconds", "2"])
    assert_quantiles_over_frames(out, min_features=8)
    assert json.loads((out / "meta" / "info.json").read_text())["total_episodes"] >= 4

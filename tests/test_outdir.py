"""`run` never deletes what it reads, replaces a dataset only when asked, and refuses settings that cannot work
before it starts; cached detections belong to one video's content."""
import shutil

import av
import numpy as np
import pytest

from ego2lerobot import cli
from ego2lerobot.cli import main
from test_steps import clip  # noqa: F401  (fixture: source/clip.mp4 and its cached hand track)


def run(clip, out, *extra):  # noqa: F811
    video, cache = clip
    main(["run", str(video), "--out", str(out), "--cache", str(cache), "--hfov", "90", "--width", "64", *extra])


def test_a_dataset_is_replaced_only_with_overwrite(tmp_path, clip):  # noqa: F811
    pytest.importorskip("lerobot")
    out = tmp_path / "work" / "ds"
    run(clip, out)
    marker = out / "meta" / "kept.txt"
    marker.write_text("first run")
    with pytest.raises(SystemExit, match="--overwrite"):
        run(clip, out)
    assert marker.exists()
    run(clip, out, "--overwrite")
    assert (out / "meta" / "info.json").exists() and not marker.exists()


def test_out_that_holds_the_input_video_is_refused_and_nothing_is_deleted(tmp_path, clip):  # noqa: F811
    video, _ = clip
    for out in (video.parent, video.parent.parent):
        with pytest.raises(SystemExit, match="input"):
            run(clip, out, "--overwrite")
    assert video.exists()


def test_a_folder_that_is_not_a_dataset_is_never_removed(tmp_path, clip):  # noqa: F811
    out = tmp_path / "notes"
    out.mkdir()
    (out / "todo.txt").write_text("mine")
    with pytest.raises(SystemExit, match="not a LeRobot dataset"):
        run(clip, out, "--overwrite")
    assert (out / "todo.txt").read_text() == "mine"


@pytest.mark.parametrize("extra, message", [
    (["--step", "0"], "--step"),
    (["--step", "60"], "less than one frame per second"),  # 30 fps / 60
    (["--width", "641"], "even"),
    (["--max-seconds", "0"], "--max-seconds"),
    (["--per-video", "-1"], "--per-video"),
    (["--min-coverage", "1.5"], "--min-coverage"),
    (["--min-seconds", "2", "--max-seconds", "2.5"], "twice"),  # a 3 s stretch could only become two 1.5 s steps
])
def test_settings_that_cannot_work_are_refused_before_anything_is_written(tmp_path, clip, extra, message):  # noqa: F811
    out = tmp_path / "work" / "ds"
    with pytest.raises(SystemExit, match=message):
        run(clip, out, *extra)
    assert not out.exists()


def video_of(path, frames, level=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=30)
        s.width, s.height, s.pix_fmt = 160, 80, "yuv420p"
        for i in range(frames):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((80, 160, 3), level + i, np.uint8), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


def test_two_videos_with_one_name_never_share_detections(tmp_path, monkeypatch):
    """factoryA/clip.mp4 and factoryB/clip.mp4 written to the same cache: B must be detected, not given A's hands.
    A cache file named after the file only (version 0.1) is used only when it fits the video."""
    from test_steps import track_with
    a = video_of(tmp_path / "factoryA" / "clip.mp4", 60)
    b = video_of(tmp_path / "factoryB" / "clip.mp4", 90, level=100)
    cache = tmp_path / "cache"
    cache.mkdir()
    found = {}

    def detect(video, view=None):
        found[str(video)] = track_with([0.8] * (60 if "factoryA" in str(video) else 90), width=160, height=80)
        return found[str(video)]

    monkeypatch.setattr(cli, "detect", detect)
    assert cli.track_path(a, cache) != cli.track_path(b, cache)
    track_a = cli.cached_track(a, cache)
    assert len(cli.cached_track(b, cache).score) == 90 and str(b) in found
    found.clear()
    assert len(cli.cached_track(a, cache).score) == 60 and not found  # from the cache
    moved = tmp_path / "moved" / "clip.mp4"
    moved.parent.mkdir()
    shutil.copy2(a, moved)
    assert cli.track_path(moved, cache) == cli.track_path(a, cache)  # the same content keeps its cache

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    track_a.save(legacy / "clip.hands.npz")  # 60 frames, named after the file only
    assert len(cli.cached_track(b, legacy).score) == 90 and str(b) in found  # 90-frame video: not used
    found.clear()
    assert len(cli.cached_track(a, legacy).score) == 60 and not found  # fits: used


def test_two_inputs_with_one_name_are_refused(tmp_path, clip):  # noqa: F811
    video, cache = clip
    other = tmp_path / "elsewhere" / video.name
    other.parent.mkdir()
    shutil.copy2(video, other)
    with pytest.raises(SystemExit, match="share the name"):
        main(["run", str(video), str(other), "--out", str(tmp_path / "ds"), "--cache", str(cache)])

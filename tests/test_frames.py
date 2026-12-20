"""Frame numbers come from timestamps, the same way in every pass (frames.py)."""
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ego2lerobot.caption import keyframes
from ego2lerobot.export import frames_between
from ego2lerobot.frames import frame_slots, sample_slots


def fake(pts, start_time=0):
    stream = SimpleNamespace(start_time=start_time, time_base=Fraction(1, 30))
    return [SimpleNamespace(pts=p, name=f"f{k}") for k, p in enumerate(pts)], stream


def test_a_missing_moment_repeats_the_previous_frame_and_a_second_frame_in_one_moment_is_left_out():
    frames, stream = fake([0, 1, 3, 3, 4])
    counts = {}
    out = [(i, f.name) for i, f in frame_slots(frames, stream, 30.0, counts=counts)]
    assert out == [(0, "f0"), (1, "f1"), (2, "f1"), (3, "f2"), (4, "f4")]
    assert counts == {"repeated": 1, "dropped": 1}
    assert [i for i, _ in frame_slots(*fake([0, 1, 3, 4]), 30.0, fill=False)] == [0, 1, 3, 4]


def test_slots_count_from_the_stream_start_and_begin_at_first():
    frames, stream = fake([10, 11, 12, 13, 14], start_time=10)
    assert [(i, f.name) for i, f in frame_slots(frames, stream, 30.0, first=2)] == [(2, "f2"), (3, "f3"), (4, "f4")]


def write_video(path, pts, rate=30):
    """A small video whose frame k is grey level 8k, at the given timestamps (in 1/rate s)."""
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=rate)
        s.width, s.height, s.pix_fmt = 32, 16, "yuv420p"
        s.codec_context.time_base = Fraction(1, rate)
        for k, p in enumerate(pts):
            frame = av.VideoFrame.from_ndarray(np.full((16, 32, 3), 8 * k, np.uint8), format="rgb24")
            frame.pts, frame.time_base = p, Fraction(1, rate)
            for packet in s.encode(frame):
                c.mux(packet)
        for packet in s.encode():
            c.mux(packet)
    return path


def grey(image):
    return int(np.asarray(image)[0, 0, 0])


def test_export_stores_the_frame_that_detection_labelled_in_a_variable_rate_video(tmp_path, monkeypatch):
    """hands.detect numbers frames from the start; export seeks and numbers them again. With a skipped moment (decoded
    frame 2 sits at time slot 3), both must still agree on which image is frame i, or one frame's hands would be
    stored on another frame's image."""
    pytest.importorskip("mediapipe")
    from mediapipe.tasks.python import vision

    from ego2lerobot import hands

    seen = {}

    class Landmarker:  # records the image hands.detect gives for each frame; finds no hands
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def detect_for_video(self, image, ms):
            seen[ms] = grey(image.numpy_view())
            return SimpleNamespace(handedness=[], hand_landmarks=[], hand_world_landmarks=[])

    monkeypatch.setattr(hands, "model_path", lambda: tmp_path / "unused.task")
    monkeypatch.setattr(vision.HandLandmarker, "create_from_options", lambda options: Landmarker())
    video = write_video(tmp_path / "vfr.mp4", [0, 1, 3, 4, 5, 6, 7, 8, 9, 10])
    track = hands.detect(video, progress=False)
    detected = {round(ms * track.fps / 1000): value for ms, value in seen.items()}
    assert sorted(detected) == list(range(len(track.score)))
    exported = {i: grey(img) for i, img in frames_between(video, 3, len(track.score), track.fps, 32, 16)}
    assert exported == {i: v for i, v in detected.items() if i >= 3}


def test_fixed_mode_keyframes_count_from_the_stream_start(tmp_path):
    """--segment fixed captions: with a stream that starts at 0.5 s, frame 0 is the first frame, not the one at 0.5 s
    after the file's zero."""
    video = write_video(tmp_path / "late.mp4", list(range(15, 23)))
    with av.open(str(video)) as c:
        decoded = [grey(f.to_ndarray(format="rgb24")) for f in c.decode(c.streams.video[0])]
    paths = keyframes(video, 0, 8, 30.0, 2, tmp_path, width=32)
    assert len(paths) == 2
    from PIL import Image
    assert [grey(Image.open(p)) for p in paths] == pytest.approx([decoded[2], decoded[6]], abs=6)


def test_sample_slots_keep_time_when_the_rate_does_not_divide():
    assert sample_slots(10, 20, 30.0, 15) == [10, 12, 14, 16, 18]
    slots = sample_slots(0, 375, 25.0, 12)  # 15 s at 25 fps stored at 12 fps
    assert len(slots) == 180
    assert set(np.diff(slots)) <= {2, 3}
    error = np.abs(np.array(slots) / 25.0 - np.arange(len(slots)) / 12)
    assert error.max() <= 0.5 / 25 + 1e-9  # never more than half a source frame off, where every 2nd frame drifts 0.6 s


def test_an_episode_of_one_frame_after_ten_longer_ones_is_left_out(tmp_path):
    """LeRobot 0.7.1 writes episode metadata ten at a time and could not add a one-frame episode to a batch of longer
    ones (its statistics have another shape), so the export leaves such episodes out."""
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from ego2lerobot.camera import Camera
    from ego2lerobot.export import Episode, write_dataset
    from ego2lerobot.hands import HandTrack
    from ego2lerobot.segments import Segment

    n = 24
    video = write_video(tmp_path / "clip.mp4", list(range(n)))
    track = HandTrack(np.zeros((n, 2, 21, 2), np.float32), np.zeros((n, 2, 21, 3), np.float32),
                      np.zeros((n, 2), np.float32), 30.0, 32, 16)
    camera = Camera.from_fov(32, 16, 90)
    segments = [Segment(2 * k, 2 * k + 2, 1.0, 0.0) for k in range(10)] + [Segment(20, 21, 1.0, 0.0)]
    episodes = [Episode(video, camera, track, seg, "test") for seg in segments]
    summary = write_dataset(episodes, tmp_path / "ds", "local/test", width=32, step=1)
    assert summary["episodes"] == 10 and summary["skipped_short"] == 1 and summary["frames"] == 20
    assert LeRobotDataset("local/test", root=tmp_path / "ds").num_episodes == 10


def test_videos_are_h264_on_macos_and_lerobots_default_elsewhere(tmp_path):
    """LeRobot's default AV1 encoder (SVT-AV1 in PyAV's wheels) can crash the process on macOS when an encoder is
    freed, so on macOS the export writes H.264. Other systems, and a LeRobot without `rgb_encoder`, keep LeRobot's
    default."""
    pytest.importorskip("lerobot")
    import sys

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from ego2lerobot.camera import Camera
    from ego2lerobot.export import Episode, video_encoder, write_dataset
    from ego2lerobot.hands import HandTrack
    from ego2lerobot.segments import Segment

    assert video_encoder(LeRobotDataset.create, "linux") == {}
    assert video_encoder(lambda repo_id, fps, features: None, "darwin") == {}
    assert video_encoder(LeRobotDataset.create, "darwin")["rgb_encoder"].vcodec == "h264"

    n = 8
    video = write_video(tmp_path / "clip.mp4", list(range(n)))
    track = HandTrack(np.zeros((n, 2, 21, 2), np.float32), np.zeros((n, 2, 21, 3), np.float32),
                      np.zeros((n, 2), np.float32), 30.0, 32, 16)
    camera = Camera.from_fov(32, 16, 90)
    episodes = [Episode(video, camera, track, Segment(4 * k, 4 * k + 4, 1.0, 0.0), "test") for k in range(2)]
    write_dataset(episodes, tmp_path / "ds", "local/test", width=32, step=1)
    files = sorted((tmp_path / "ds" / "videos").rglob("*.mp4"))
    assert files
    with av.open(str(files[0])) as c:
        codec = c.streams.video[0].codec_context.name
    if sys.platform == "darwin":
        assert codec == "h264"
    else:
        assert codec != "h264"  # LeRobot's default (AV1); the decoder's name depends on the build
    assert LeRobotDataset("local/test", root=tmp_path / "ds").num_episodes == 2

"""Left and right: one label per tracked hand (hands.consistent_sides), the same-label tie-break, and `run`."""
import json

import numpy as np
import pytest

from ego2lerobot.hands import HandTrack, consistent_sides, follow_hands, forearm_x, sides_for


def hand(x: float, y: float = 300.0, size: float = 80.0, angle: float = 0.0) -> np.ndarray:
    """21 keypoints of a hand with the wrist at (x, y) and the fingers pointing `angle` degrees right of straight up
    (the forearm points the other way)."""
    a = np.radians(angle)
    along, across = np.array([np.sin(a), -np.cos(a)]), np.array([np.cos(a), np.sin(a)])
    kp = np.zeros((21, 2))
    kp[0] = (x, y)
    for j in range(1, 21):
        finger, joint = (j - 1) // 4, (j - 1) % 4
        kp[j] = kp[0] + size * ((0.4 + 0.15 * joint) * along + (finger - 2) / 5 * across)
    kp[9] = kp[0] + 0.45 * size * along
    return kp


def track_of(frames: list[list[tuple[int, np.ndarray, float]]], width=1000, height=600) -> HandTrack:
    """frames[t] = [(slot MediaPipe gave, keypoints, handedness score), ...]."""
    n = len(frames)
    kp, world, score = np.zeros((n, 2, 21, 2)), np.zeros((n, 2, 21, 3)), np.zeros((n, 2))
    for t, found in enumerate(frames):
        for slot, k, sc in found:
            kp[t, slot], score[t, slot] = k, sc
            world[t, slot, :, 0] = slot + 1  # marks which detection ended up where
    return HandTrack(kp, world, score, 30.0, width, height)


def test_same_label_pair_is_split_by_position():
    assert sides_for([True, True], [0.7, 0.2]) == [1, 0]
    assert sides_for([False, False], [0.2, 0.7]) == [0, 1]
    assert sides_for([False, True], [0.2, 0.7]) == [1, 0]
    assert sides_for([True], [0.9]) == [0]


def test_a_flicker_inside_one_tracked_hand_is_relabelled():
    frames = [[(0, hand(300 + 2 * t), 0.9)] for t in range(30)]
    for t in (10, 11, 12):
        frames[t] = [(1, hand(300 + 2 * t), 0.6)]
    track = track_of(frames)
    assert len(follow_hands(track)) == 1
    fixed, stats = consistent_sides(track)
    assert (fixed.score[:, 0] > 0).all() and (fixed.score[:, 1] == 0).all()
    assert stats["relabelled"] == 3 and stats["hand_frames"] == 30 and stats["relabelled_share"] == 0.1


def test_two_hands_far_apart_take_the_side_their_forearms_are_on():
    # MediaPipe calls the hand on the left "right" and the hand on the right "left" in every frame
    frames = [[(1, hand(250, angle=15), 0.7), (0, hand(750, angle=-15), 0.7)] for _ in range(20)]
    fixed, stats = consistent_sides(track_of(frames))
    assert (fixed.kp[:, 0, 0, 0] == 250).all() and (fixed.kp[:, 1, 0, 0] == 750).all()
    assert stats["relabelled"] == 40
    # without the position vote the labels stay as they were (one label per hand, never both the same)
    fixed, stats = consistent_sides(track_of(frames), position=0)
    assert (fixed.kp[:, 0, 0, 0] == 750).all() and stats["relabelled"] == 0


def test_crossed_hands_follow_the_forearm_not_the_wrist():
    # the left hand reaches over to the right of the right hand: the wrists cross, the forearms do not
    left, right = hand(560, size=240, angle=70), hand(440, size=240, angle=-70)
    assert forearm_x(left) + 50 < forearm_x(right)
    frames = [[(1, left, 0.9), (0, right, 0.9)] for _ in range(20)]  # MediaPipe swapped them
    fixed, stats = consistent_sides(track_of(frames))
    assert stats["relabelled"] == 40 and (fixed.kp[:, 0, 0, 0] == 560).all()


def test_one_hand_found_twice_keeps_the_better_detection():
    frames = [[(0, hand(400), 0.9)] for _ in range(20)]
    for t in range(5, 8):
        frames[t] = [(0, hand(400), 0.9), (1, hand(403), 0.5)]
    fixed, stats = consistent_sides(track_of(frames))
    assert stats["duplicates_dropped"] == 3
    assert (fixed.score[:, 1] == 0).all() and (fixed.score[:, 0] == 0.9).all()


def test_two_hands_in_view_together_never_share_a_label():
    # hand A (x 300) is "left" in frames 0-19. Hand B (x 720) is "right" while A is in view (10-19) and "left" once
    # it is alone (20-39). B was seen next to A, so B is the right hand throughout.
    frames = [[] for _ in range(40)]
    for t in range(20):
        frames[t].append((0, hand(300), 0.9))
    for t in range(10, 40):
        frames[t].append((1 if t < 20 else 0, hand(720), 0.9))
    fixed, stats = consistent_sides(track_of(frames), position=0)
    assert (fixed.kp[:20, 0, 0, 0] == 300).all()
    assert (fixed.kp[10:, 1, 0, 0] == 720).all() and (fixed.score[20:, 0] == 0).all()
    assert stats["relabelled"] == 20


def test_short_tracked_hands_keep_their_labels():
    frames = [[(1, hand(400), 0.8)] for _ in range(3)]
    fixed, stats = consistent_sides(track_of(frames))
    assert (fixed.score[:, 1] > 0).all() and stats["relabelled"] == 0 and stats["tracked_hands"] == 0


def test_applying_it_twice_changes_nothing():
    rng = np.random.default_rng(1)
    frames = []
    for t in range(60):
        found = [(int(rng.random() < 0.15), hand(300 + t, angle=10), 0.8)]
        if t % 3:
            found.append((int(rng.random() < 0.8), hand(700 - t, angle=-10), 0.7))
        if len(found) == 2 and found[0][0] == found[1][0]:
            found[1] = (1 - found[0][0], *found[1][1:])
        frames.append(found)
    once, _ = consistent_sides(track_of(frames))
    twice, stats = consistent_sides(once)
    assert stats["relabelled"] == 0 and (twice.kp == once.kp).all()


# ---------- `run` ----------

def test_run_records_the_relabelling_and_can_keep_raw_labels(tmp_path):
    pytest.importorskip("lerobot")
    import av
    from ego2lerobot.cli import main

    source, cache = tmp_path / "source", tmp_path / "work" / "ds_cache"
    source.mkdir()
    cache.mkdir(parents=True)
    video = source / "clip.mp4"
    with av.open(str(video), "w") as c:
        s = c.add_stream("mpeg4", rate=30)
        s.width, s.height, s.pix_fmt = 160, 96, "yuv420p"
        for i in range(120):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((96, 160, 3), i, np.uint8), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    frames = [[(1 if 40 <= t < 46 else 0, hand(50, 80, 30) + [0.1 * t, 0], 0.9)] for t in range(120)]
    track = track_of(frames, 160, 96)
    track.world[:] = 0
    track.world[:, :, 9] = (0, -0.09, 0)
    track.world[:, :, 4] = (0, -0.1, 0)
    track.world[:, :, 8] = (0.05, -0.1, 0)
    track.save(cache / "clip.hands.npz")
    base = ["run", str(video), "--cache", str(cache), "--hfov", "90", "--width", "64", "--segment", "fixed"]

    main(base + ["--out", str(tmp_path / "work" / "ds")])
    run = json.loads((tmp_path / "work" / "ds" / "meta" / "run.json").read_text())
    assert run["settings"]["consistent_sides"] is True
    assert run["videos"][0]["sides"]["relabelled"] == 6
    report = json.loads((tmp_path / "work" / "ds" / "qc_report.json").read_text())
    assert report["overall"]["sides"]["relabelled"] == 6
    assert report["videos"][0]["right_detected"] == 0.0  # QC sees the labels `run` used
    assert "| Left/right labels | one label per tracked hand: 6 of 120" in (tmp_path / "work" / "ds" / "qc_report.md").read_text()
    assert HandTrack.load(cache / "clip.hands.npz").score[40, 1] > 0  # the cache keeps MediaPipe's labels

    main(base + ["--out", str(tmp_path / "work" / "raw"), "--raw-handedness"])
    run = json.loads((tmp_path / "work" / "raw" / "meta" / "run.json").read_text())
    report = json.loads((tmp_path / "work" / "raw" / "qc_report.json").read_text())
    assert run["settings"]["consistent_sides"] is False and "sides" not in run["videos"][0]
    assert report["overall"]["sides"] == {"enabled": False} and report["videos"][0]["right_detected"] == 0.05

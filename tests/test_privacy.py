"""Face blurring (--blur-faces): boxes held across frames, boxes on the wearer's hands ignored, the hands kept sharp inside
blurred and manual boxes, `run` off by default."""
import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from ego2lerobot.privacy import FaceBlurrer, hand_boxes, hull, overlap


class Faces:
    """A stub detector: `boxes[k]` (x, y, w, h) on the k-th call."""

    def __init__(self, boxes):
        self.boxes, self.calls = list(boxes), 0

    def detect(self, bgr):
        found = self.boxes[self.calls] if self.calls < len(self.boxes) else []
        self.calls += 1
        return 1, (np.array([[*b, *([0] * 10), 0.9] for b in found], np.float32) if found else None)


def noise(n, h=60, w=80, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def test_blur_changes_only_the_padded_box():
    image = noise(1)[0]
    before = image.copy()
    FaceBlurrer(80, 60, pad=0.0, detector=Faces([])).blur(image, [(20, 10, 24, 24)])
    inside, outside = np.zeros((60, 80), bool), np.ones((60, 80), bool)
    inside[10:34, 20:44] = True
    outside[10:34, 20:44] = False
    assert image[inside].std() < before[inside].std() / 3
    assert (image[outside] == before[outside]).all()


def test_a_face_is_held_for_a_few_frames_and_hands_are_not_faces():
    frames = noise(12)
    face, fist = (5, 5, 20, 20), (50, 30, 20, 20)
    seen = [[face] if k == 5 else [fist] if k == 9 else [] for k in range(12)]
    hands = [[(45.0, 25.0, 30.0, 30.0)] for _ in range(12)]  # the wearer's hand box covers the fist detection
    before = [f.copy() for f in frames]
    out = FaceBlurrer(80, 60, hold=2, detector=Faces(seen)).episode(frames, hands)
    assert out == {"frames_with_face": 1, "frames_blurred": 5, "boxes_on_hands_dropped": 1}
    changed = [k for k in range(12) if (frames[k] != before[k]).any()]
    assert changed == [3, 4, 5, 6, 7]
    assert (frames[9] == before[9]).all()


def hand_at(x0, y0, size=12, seed=1):
    """21 keypoints (x, y) of one hand, spread over a `size`-pixel square at (x0, y0)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, size, (21, 2)) + (x0, y0)
    pts[:4] = [(x0, y0), (x0 + size, y0), (x0, y0 + size), (x0 + size, y0 + size)]
    return pts


def hand_mask(pts, h=60, w=80):
    import cv2

    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull(pts), 1)
    return mask.astype(bool)


def test_a_manual_box_is_blurred_but_the_hand_inside_it_stays_sharp():
    frames = noise(3)
    before = [f.copy() for f in frames]
    pts = hand_at(44, 24)
    box = (30, 10, 40, 40)  # covers the hand and the pixels around it
    extra = [[], [box], []]
    out = FaceBlurrer(80, 60, pad=0.0, hold=0, detector=Faces([])).episode(frames, hand_points=[[pts]] * 3,
                                                                           extra=extra)
    assert out == {"frames_with_face": 0, "frames_blurred": 1, "boxes_on_hands_dropped": 0}
    assert (frames[0] == before[0]).all() and (frames[2] == before[2]).all()
    hand = hand_mask(pts)
    inside = np.zeros((60, 80), bool)
    inside[10:50, 30:70] = True
    assert hand.sum() > 200 and (inside & ~hand).sum() > 400
    assert (frames[1][hand] == before[1][hand]).all()
    ring = inside & ~hand
    assert frames[1][ring].std() < before[1][ring].std() / 3
    assert (frames[1][~inside] == before[1][~inside]).all()


def test_a_box_on_the_hand_is_dropped_and_a_face_beside_it_is_blurred_around_the_hand():
    frames = noise(1)
    before = frames[0].copy()
    pts = hand_at(44, 24)
    on_hand, face = (46, 26, 8, 8), (30, 10, 20, 20)  # a fist detection; a face that touches the hand
    out = FaceBlurrer(80, 60, pad=0.0, hold=0, detector=Faces([[on_hand, face]])).episode(frames,
                                                                                          hand_points=[[pts]])
    assert out == {"frames_with_face": 1, "frames_blurred": 1, "boxes_on_hands_dropped": 1}
    hand = hand_mask(pts)
    inside = np.zeros((60, 80), bool)
    inside[10:30, 30:50] = True
    assert (inside & hand).sum() > 20
    assert (frames[0][hand] == before[hand]).all()
    assert frames[0][inside & ~hand].std() < before[inside & ~hand].std() / 3


def test_hand_boxes_and_overlap():
    kp = np.zeros((2, 21, 3))
    kp[0, :, 0], kp[0, :, 1], kp[0, :, 2] = np.linspace(100, 140, 21), np.linspace(50, 90, 21), 0.9
    boxes = hand_boxes(kp, np.array([1, 0]))
    assert len(boxes) == 1
    x, y, w, h = boxes[0]
    assert x < 100 and y < 50 and x + w > 140 and y + h > 90
    assert overlap((110, 60, 10, 10), boxes) == 1.0
    assert overlap((0, 0, 10, 10), boxes) == 0.0


def test_run_blurs_only_with_the_flag(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    from ego2lerobot import privacy
    from ego2lerobot.cli import main
    import av
    from test_steps import track_with

    source, cache = tmp_path / "source", tmp_path / "work" / "ds_cache"
    source.mkdir()
    cache.mkdir(parents=True)
    video = source / "clip.mp4"
    with av.open(str(video), "w") as c:
        s = c.add_stream("mpeg4", rate=30)
        s.width, s.height, s.pix_fmt = 160, 80, "yuv420p"
        for i in range(120):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((80, 160, 3), i * 2, np.uint8), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    track_with([0.8] * 120, width=160, height=80, centre=(80.0, 40.0), spread=5.0).save(cache / "clip.hands.npz")
    made = []

    class Stub(FaceBlurrer):
        def __init__(self, width, height):
            super().__init__(width, height, detector=Faces([[(1, 1, 8, 8)]] * 1000))
            made.append((width, height))

    monkeypatch.setattr(privacy, "FaceBlurrer", Stub)
    base = ["run", str(video), "--cache", str(cache), "--hfov", "90", "--width", "64", "--segment", "fixed"]
    main(base + ["--out", str(tmp_path / "work" / "plain")])
    info = json.loads((tmp_path / "work" / "plain" / "meta" / "episodes_info.json").read_text())
    report = json.loads((tmp_path / "work" / "plain" / "qc_report.json").read_text())
    assert not made and all("privacy" not in e for e in info)
    assert report["overall"]["faces"] == {"enabled": False}

    main(base + ["--out", str(tmp_path / "work" / "blurred"), "--blur-faces"])
    out = tmp_path / "work" / "blurred"
    info = json.loads((out / "meta" / "episodes_info.json").read_text())
    report = json.loads((out / "qc_report.json").read_text())
    assert made == [(64, 32)]
    assert all(e["privacy"]["frames_blurred"] == e["frames"] for e in info)
    assert json.loads((out / "meta" / "run.json").read_text())["settings"]["blur_faces"] is True
    faces = report["overall"]["faces"]
    assert faces["enabled"] and faces["frames_blurred"] == faces["frames"] == sum(e["frames"] for e in info)
    assert "| Face blurring | on: " in (out / "qc_report.md").read_text()

"""Hand keypoints from video, lifted to 3D, and wrist/grip pseudo-actions."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .camera import Camera
from .frames import frame_slots

SIDES = ("left", "right")
JOINTS = ("wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip", "index_dip", "index_tip",
          "middle_mcp", "middle_pip", "middle_dip", "middle_tip", "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
          "little_mcp", "little_pip", "little_dip", "little_tip")
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17))

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
DETECT_WIDTH = 960


def model_path() -> Path:
    """MediaPipe Hand Landmarker (Apache 2.0), downloaded once to ~/.cache/ego2lerobot."""
    path = Path.home() / ".cache" / "ego2lerobot" / "hand_landmarker.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(path)
    return path


@dataclass
class HandTrack:
    """Per-frame detections for one video; index 0 is the left hand, 1 the right.

    kp:    (N, 2, 21, 2) pixels in the original video
    world: (N, 2, 21, 3) MediaPipe metric hand shape, metres, centred on the hand
    score: (N, 2) handedness confidence, 0 where the hand was not found
    """

    kp: np.ndarray
    world: np.ndarray
    score: np.ndarray
    fps: float
    width: int
    height: int

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, kp=self.kp, world=self.world, score=self.score, fps=self.fps, width=self.width, height=self.height)

    @classmethod
    def load(cls, path: str | Path) -> HandTrack:
        d = np.load(path)
        return cls(d["kp"], d["world"], d["score"], float(d["fps"]), int(d["width"]), int(d["height"]))

    def slice(self, start: int, end: int) -> HandTrack:
        return HandTrack(self.kp[start:end], self.world[start:end], self.score[start:end], self.fps, self.width, self.height)

    def summary(self) -> dict:
        s = self.score
        return {"frames": len(s), "any_hand": round(float((s.max(1) > 0).mean()), 3), "two_hands": round(float((s.min(1) > 0).mean()), 3)}


def detect(video: str | Path, min_confidence: float = 0.4, progress: bool = True, view=None) -> HandTrack:
    """Run MediaPipe Hand Landmarker (video mode, tracking between frames) on every frame.

    `view` (e.g. rectify.PinholeView) changes what MediaPipe sees: frames are decoded at `view.size`, passed through
    `view.image`, and keypoints come back to original pixels through `view.to_source`.
    """
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path())), running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=min_confidence, min_hand_presence_confidence=min_confidence, min_tracking_confidence=min_confidence)
    container = av.open(str(video))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    fps = float(stream.average_rate)
    width, height = stream.codec_context.width, stream.codec_context.height
    dw = min(DETECT_WIDTH, width)
    dh = round(height * dw / width / 2) * 2
    if view is not None:
        dw, dh = view.size
    kp, world, score = [], [], []
    counts = {}
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for n, frame in frame_slots(container.decode(stream), stream, fps, counts=counts):  # n: frames.py
            image = frame.to_ndarray(format="rgb24", width=dw, height=dh)
            if view is not None:
                image = view.image(image)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=image), int(n * 1000 / fps))
            f_kp = np.zeros((2, 21, 2), np.float32)
            f_world = np.zeros((2, 21, 3), np.float32)
            f_score = np.zeros(2, np.float32)
            # Checked on Egocentric-10K: hands labelled "Left" sit in the left half of the frame 85% of the time,
            # so the labels already match a non-mirrored first-person view.
            sides = sides_for([h[0].category_name == "Left" for h in result.handedness],
                              [float(np.mean([p.x for p in lms])) for lms in result.hand_landmarks])
            for side, lms, wlms, hand in zip(sides, result.hand_landmarks, result.hand_world_landmarks, result.handedness):
                if hand[0].score <= f_score[side]:
                    continue
                if view is None:
                    f_kp[side] = [(p.x * width, p.y * height) for p in lms]
                else:
                    f_kp[side] = view.to_source(np.array([(p.x * dw, p.y * dh) for p in lms]))
                f_world[side] = [(p.x, p.y, p.z) for p in wlms]
                f_score[side] = hand[0].score
            kp.append(f_kp)
            world.append(f_world)
            score.append(f_score)
            if progress and n and n % 3000 == 0:
                print(f"{Path(video).name}: {n} frames", flush=True)
    container.close()
    if not kp:
        raise ValueError(f"{video}: no video frames could be decoded")
    if counts.get("repeated") or counts.get("dropped"):
        print(f"{Path(video).name}: variable frame timing; {counts['repeated']} frames shown twice and "
              f"{counts['dropped']} left out to keep a constant {fps:g} fps (frames.py)", flush=True)
    return HandTrack(np.array(kp), np.array(world), np.array(score), fps, width, height)


def sides_for(is_left: list[bool], x: list[float]) -> list[int]:
    """Slot (0 left, 1 right) for each hand MediaPipe found in one frame. When two hands get the same label, the one
    further left in the image is the left hand, rather than one of them being dropped."""
    if len(is_left) == 2 and is_left[0] == is_left[1]:
        return [0, 1] if x[0] <= x[1] else [1, 0]
    return [0 if left else 1 for left in is_left]


# ---------- left and right made consistent along each tracked hand ----------

SIDE_MOVE = 0.6       # a detection continues a tracked hand when its keypoints moved less than this share of its size
SIDE_GAP = 3          # frames a tracked hand may be missing and still be continued
SIDE_MIN = 5          # tracked hands shorter than this keep MediaPipe's labels
SIDE_SAME = 0.25      # two detections nearer than this share of the hand's size are one hand found twice
SIDE_APART = 0.05     # two hands vote by position when their forearms are this share of the image width apart
SIDE_POSITION = 5.0   # weight of one such frame, against MediaPipe's handedness score (at most 1) per frame


def _size(kp: np.ndarray) -> float:
    return max(20.0, float(np.ptp(kp, 0).max()))


def forearm_x(kp: np.ndarray) -> float:
    """x of the point one palm length beyond the wrist, away from the middle knuckle: on the forearm. Two hands can
    cross; the forearms of a person at work rarely do."""
    return float(2 * kp[0, 0] - kp[9, 0])


def follow_hands(track: HandTrack, max_move: float = SIDE_MOVE, max_gap: int = SIDE_GAP) -> list[list[tuple[int, int]]]:
    """The detections of each physical hand, [(frame, slot), ...], linked frame to frame by position alone.

    A detection continues a tracked hand seen in the last `max_gap` frames when its 21 keypoints moved less than
    `max_move` times the hand's size on average. Nearest pairs are linked first. A link is skipped when the other
    detection of that frame is almost as near (hands that touch), so that two hands are never joined into one."""
    live: list[list] = []  # [last frame, last keypoints, items]
    done: list[list] = []
    for t in range(len(track.score)):
        found = [s for s in range(2) if track.score[t, s] > 0]
        done += [h for h in live if t - h[0] > max_gap]
        live = [h for h in live if t - h[0] <= max_gap]
        cost = {}
        for a, h in enumerate(live):
            for s in found:
                d = float(np.linalg.norm(track.kp[t, s] - h[1], axis=1).mean())
                if d < max_move * _size(h[1]):
                    cost[(a, s)] = d
        used_a, used_s = set(), set()
        for (a, s), d in sorted(cost.items(), key=lambda x: x[1]):
            if a in used_a or s in used_s:
                continue
            if any(c < 1.5 * d for (a2, s2), c in cost.items() if a2 == a and s2 != s):
                continue
            used_a.add(a)
            used_s.add(s)
            live[a][0], live[a][1] = t, track.kp[t, s].copy()
            live[a][2].append((t, s))
        live += [[t, track.kp[t, s].copy(), [(t, s)]] for s in found if s not in used_s]
    return [h[2] for h in done + live]


def consistent_sides(track: HandTrack, min_len: int = SIDE_MIN, position: float = SIDE_POSITION) -> tuple[HandTrack, dict]:
    """`track` with one label per tracked hand, and counts for meta/run.json.

    MediaPipe labels each frame on its own, so a hand's label can flip for a few frames, and the same hand is
    sometimes found twice under both labels. Here:
      1. Of two detections that lie on top of each other (SIDE_SAME), the one with the lower score is dropped.
      2. Detections are linked into tracked hands by position alone (follow_hands).
      3. Each tracked hand of at least `min_len` frames gets one label by a vote over its frames: MediaPipe's
         handedness score for the label it gave, and, in frames with both hands well apart (SIDE_APART), `position`
         for the side its forearm is on (forearm_x).
      4. Tracked hands are placed longest and most certain first. One that is in view together with an already placed
         hand of the same label takes the other label, since two hands seen together are never both left. Shorter
         tracked hands keep their labels where the slot is free."""
    n = len(track.score)
    score = track.score.copy()
    both = np.flatnonzero((score > 0).all(1))
    same = [t for t in both if np.linalg.norm(track.kp[t, 0] - track.kp[t, 1], axis=1).mean()
            < SIDE_SAME * min(_size(track.kp[t, 0]), _size(track.kp[t, 1]))]
    for t in same:
        score[t, int(score[t, 0] >= score[t, 1])] = 0
    clean = HandTrack(track.kp, track.world, score, track.fps, track.width, track.height)
    plan = []
    for items in follow_hands(clean):
        vote = 0.0
        for t, s in items:
            vote += score[t, s] if s == 1 else -score[t, s]
            if position and score[t, 1 - s] > 0:
                apart = forearm_x(track.kp[t, s]) - forearm_x(track.kp[t, 1 - s])
                if abs(apart) > SIDE_APART * track.width:
                    vote += position if apart > 0 else -position
        plan.append((len(items) >= min_len, abs(vote), items, int(vote > 0)))
    plan.sort(key=lambda p: (not p[0], -p[1]))
    owner = np.zeros((n, 2), bool)
    moved = np.zeros((n, 2), np.int8) - 1  # new slot of the detection in (frame, old slot); -1: none
    for long_enough, _, items, side in plan:
        if long_enough:
            clash = [sum(owner[t, k] for t, _ in items) for k in (0, 1)]
            if clash[side] > clash[1 - side]:
                side = 1 - side
        for t, s in items:
            want = side if long_enough else s
            slot = want if not owner[t, want] else 1 - want
            owner[t, slot] = True
            moved[t, s] = slot
    kp, world, new_score = np.zeros_like(track.kp), np.zeros_like(track.world), np.zeros_like(track.score)
    kept = list(zip(*np.nonzero(moved >= 0)))
    for t, s in kept:
        k = moved[t, s]
        kp[t, k], world[t, k], new_score[t, k] = track.kp[t, s], track.world[t, s], track.score[t, s]
    found = int((track.score > 0).sum())
    changed = int(sum(moved[t, s] != s for t, s in kept))
    stats = {"hand_frames": found, "relabelled": changed, "relabelled_share": round(changed / max(1, found), 4),
             "duplicates_dropped": len(same), "tracked_hands": sum(p[0] for p in plan)}
    return HandTrack(kp, world, new_score, track.fps, track.width, track.height), stats


def place_hand(world: np.ndarray, rays: np.ndarray) -> np.ndarray | None:
    """Put the metric hand shape `world` (21, 3) in the camera frame so that it projects onto `rays` (21, 2).

    Solves (Xj + tx) − aj (Zj + tz) = 0 and (Yj + ty) − bj (Zj + tz) = 0 for the translation t by least squares.
    The hand's scale comes from MediaPipe's average hand size, so depth carries a few centimetres of error.
    """
    a, b = rays[:, 0], rays[:, 1]
    n = len(world)
    A = np.zeros((2 * n, 3))
    y = np.zeros(2 * n)
    A[:n, 0] = 1
    A[:n, 2] = -a
    y[:n] = a * world[:, 2] - world[:, 0]
    A[n:, 1] = 1
    A[n:, 2] = -b
    y[n:] = b * world[:, 2] - world[:, 1]
    t, *_ = np.linalg.lstsq(A, y, rcond=None)
    return world + t if t[2] > 0.05 else None


def end_effector(p: np.ndarray) -> np.ndarray:
    """Wrist position, palm rotation as its first two columns (6D) and thumb–index pinch distance: 10 numbers.

    Palm frame: x from the little-finger knuckle to the index knuckle, z the palm normal, y = z × x.
    """
    wrist, index, little = p[0], p[5], p[17]
    x = index - little
    z = np.cross(index - wrist, little - wrist)
    if np.linalg.norm(x) < 1e-6 or np.linalg.norm(z) < 1e-9:
        return np.zeros(10)
    x = x / np.linalg.norm(x)
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    return np.concatenate([wrist, x, y, [np.linalg.norm(p[4] - p[8])]])


def frame_labels(track: HandTrack, i: int, camera: Camera, out_width: int, out_height: int):
    """Labels for frame i: kp2d (2, 21, 3) in the output image, kp3d (2, 21, 3), valid (2,), ee (2, 10)."""
    sx, sy = out_width / track.width, out_height / track.height
    kp2d = np.zeros((2, 21, 3))
    kp3d = np.zeros((2, 21, 3))
    valid = np.zeros(2)
    ee = np.zeros((2, 10))
    for s in range(2):
        score = float(track.score[i, s])
        if score <= 0:
            continue
        uv = track.kp[i, s].astype(np.float64)
        p3 = place_hand(track.world[i, s].astype(np.float64), camera.undistort(uv))
        if p3 is None:
            continue
        kp2d[s] = np.column_stack([uv[:, 0] * sx, uv[:, 1] * sy, np.full(21, score)])
        kp3d[s] = p3
        valid[s] = 1
        ee[s] = end_effector(p3)
    return kp2d, kp3d, valid, ee

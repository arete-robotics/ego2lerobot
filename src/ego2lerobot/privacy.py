"""Face blurring for delivered frames.

YuNet (OpenCV Zoo, MIT licence) finds faces in each exported frame. For small, distant faces it can also run on a 2x
upscale of the frame, and MediaPipe BlazeFace full range (Apache 2.0) can be added as another detector. A box is
enlarged and kept for a few frames before and after each detection, so a face missed for a moment stays blurred. Hand
detection runs earlier on the original video, so blurring never changes the hand labels.

The wearer's own hands are handled in two ways. A detection that sits mostly on a hand's keypoints is a false
detection on a fist or knuckles and is dropped. Inside any other blurred box, the pixels of the wearer's hands (the
convex hull of their keypoints, slightly enlarged) are kept sharp, so a face next to a hand is blurred without hiding
the hand.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
MODEL_PATH = Path.home() / ".cache" / "ego2lerobot" / "face_detection_yunet_2023mar.onnx"
MP_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/"
          "blaze_face_full_range.tflite")
MP_PATH = Path.home() / ".cache" / "ego2lerobot" / "blaze_face_full_range.tflite"


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def model_path() -> Path:
    return _fetch(MODEL_URL, MODEL_PATH)


class FaceBlurrer:
    """`detector` is anything with OpenCV's FaceDetectorYN `detect(bgr) -> (ok, faces)`; YuNet by default."""

    def __init__(self, width: int, height: int, score: float = 0.7, hold: int = 4, pad: float = 0.35,
                 hand_overlap: float = 0.2, detector=None, second_score: float | None = None,
                 on_hand: float = 0.5, upscale_score: float | None = None, upscale_max: float = 64.0):
        """`second_score` turns on MediaPipe BlazeFace full range at that threshold. `upscale_score` also runs YuNet on a
        2x upscale and keeps its boxes up to `upscale_max` pixels (at the original size): small faces only. `on_hand` is
        the share of a face box that must lie on one hand's keypoint box for the box to count as a false detection."""
        import cv2

        self.cv2 = cv2
        self.size = (width, height)
        self.hold, self.pad, self.hand_overlap, self.on_hand = hold, pad, hand_overlap, on_hand
        self.detector = detector or cv2.FaceDetectorYN.create(str(model_path()), "", self.size, score_threshold=score,
                                                              nms_threshold=0.3, top_k=50)
        self.upscaled, self.upscale_max = None, upscale_max
        if upscale_score is not None:
            self.upscaled = cv2.FaceDetectorYN.create(str(model_path()), "", (2 * width, 2 * height),
                                                      score_threshold=upscale_score, nms_threshold=0.3, top_k=100)
        self.second = None
        if second_score is not None:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            self.mp = mp
            self.second = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(_fetch(MP_URL, MP_PATH))),
                min_detection_confidence=second_score))

    def boxes(self, image: np.ndarray) -> list[tuple[float, float, float, float]]:
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        _, faces = self.detector.detect(bgr)
        out = [] if faces is None else [tuple(float(v) for v in f[:4]) for f in faces]  # score already ≥ threshold
        if self.upscaled is not None:
            big = self.cv2.resize(bgr, (2 * self.size[0], 2 * self.size[1]), interpolation=self.cv2.INTER_CUBIC)
            _, faces = self.upscaled.detect(big)
            for f in [] if faces is None else faces:
                b = tuple(float(v) / 2 for v in f[:4])
                if max(b[2], b[3]) <= self.upscale_max:
                    out.append(b)
        if self.second is not None:
            res = self.second.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                   data=np.ascontiguousarray(image)))
            for det in res.detections:
                bb = det.bounding_box
                out.append((float(bb.origin_x), float(bb.origin_y), float(bb.width), float(bb.height)))
        return out

    def blur(self, image: np.ndarray, boxes, protect=()) -> None:
        cv2 = self.cv2
        h, w = image.shape[:2]
        keep = image.copy() if len(protect) else None
        for x, y, bw, bh in boxes:
            px, py = bw * self.pad, bh * self.pad
            x0, y0 = max(0, int(x - px)), max(0, int(y - py))
            x1, y1 = min(w, int(x + bw + px)), min(h, int(y + bh + py))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            roi = image[y0:y1, x0:x1]
            small = cv2.resize(roi, (max(1, (x1 - x0) // 12), max(1, (y1 - y0) // 12)), interpolation=cv2.INTER_AREA)
            image[y0:y1, x0:x1] = cv2.GaussianBlur(
                cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
        if keep is not None:
            mask = np.zeros((h, w), np.uint8)
            for poly in protect:
                cv2.fillConvexPoly(mask, poly, 1)
            m = mask.astype(bool)
            image[m] = keep[m]

    def episode(self, images: list[np.ndarray], hands: list[list[tuple]] | None = None,
                hand_points: list[list[np.ndarray]] | None = None, extra: list[list[tuple]] | None = None) -> dict:
        """Blur faces in place across one episode's frames; returns counts for the report.

        `hand_points` gives, per frame, the 2D keypoints (21, 2) of each of the wearer's found hands. With it, a box
        that lies mostly on one hand's keypoints is dropped and the hands stay sharp inside other boxes. `hands` (hand
        boxes per frame, the older interface) drops any box that overlaps a hand box. `extra` gives boxes per frame
        from a manual review; they are blurred too, and the found hands inside them stay sharp."""
        found, dropped = [], 0
        protect = [[]] * len(images)
        if hand_points is not None:
            protect = [[hull(p) for p in pts] for pts in hand_points]
        for k, img in enumerate(images):
            boxes = self.boxes(img)
            if hand_points is not None:
                tight = [box_of(p, margin=4) for p in hand_points[k]]
                keep = [b for b in boxes if overlap(b, tight) < self.on_hand]
            elif hands:
                keep = [b for b in boxes if overlap(b, hands[k]) < self.hand_overlap]
            else:
                keep = boxes
            dropped += len(boxes) - len(keep)
            found.append(keep)
        blurred = 0
        for k, img in enumerate(images):
            cover = [b for j in range(max(0, k - self.hold), min(len(images), k + self.hold + 1)) for b in found[j]]
            if cover:
                self.blur(img, cover, protect[k])
            if extra and extra[k]:
                self.blur(img, extra[k], protect[k])
            if cover or (extra and extra[k]):
                blurred += 1
        return {"frames_with_face": sum(1 for f in found if f), "frames_blurred": blurred,
                "boxes_on_hands_dropped": dropped}


def hand_points(kp2d: np.ndarray, valid: np.ndarray, min_score: float = 0.3) -> list[np.ndarray]:
    """(N, 2) keypoints of each found hand, from (2, 21, 3) keypoints with a score column."""
    out = []
    for s in range(len(valid)):
        if valid[s]:
            pts = kp2d[s][kp2d[s][:, 2] >= min_score][:, :2]
            if len(pts) >= 3:
                out.append(pts.astype(np.float64))
    return out


def hand_boxes(kp2d: np.ndarray, valid: np.ndarray, min_score: float = 0.3, grow: float = 0.3) -> list[tuple]:
    """(x, y, w, h) around each valid hand's keypoints, enlarged by `grow` of its size on each side."""
    out = []
    for pts in hand_points(kp2d, valid, min_score):
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        gw, gh = (x1 - x0) * grow + 10, (y1 - y0) * grow + 10
        out.append((float(x0 - gw), float(y0 - gh), float(x1 - x0 + 2 * gw), float(y1 - y0 + 2 * gh)))
    return out


def box_of(pts: np.ndarray, margin: float = 0.0) -> tuple:
    x0, y0 = pts.min(0) - margin
    x1, y1 = pts.max(0) + margin
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def hull(pts: np.ndarray, grow: float = 0.15, px: float = 6.0) -> np.ndarray:
    """Convex hull of one hand's keypoints, pushed out from its centre by `grow` of the radius plus `px` pixels, so
    finger edges and the back of the hand are covered."""
    import cv2

    c = pts.mean(0)
    d = pts - c
    r = np.linalg.norm(d, axis=1, keepdims=True)
    grown = c + d * (1 + grow) + d / np.maximum(r, 1e-6) * px
    return cv2.convexHull(np.round(grown).astype(np.int32))


def overlap(face: tuple, hands: list[tuple]) -> float:
    """Largest share of the face box covered by one hand box."""
    fx, fy, fw, fh = face
    best = 0.0
    for hx, hy, hw, hh in hands:
        ix = max(0.0, min(fx + fw, hx + hw) - max(fx, hx))
        iy = max(0.0, min(fy + fh, hy + hh) - max(fy, hy))
        best = max(best, ix * iy / max(1e-6, fw * fh))
    return best

"""Face blurring for delivered frames.

YuNet (OpenCV Zoo, MIT licence) finds faces in each exported frame. A box is enlarged and kept for a few frames
before and after each detection, so a face missed for a moment stays blurred. Hand detection runs earlier on the
original video, so blurring never changes the hand labels.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
MODEL_PATH = Path.home() / ".cache" / "ego2lerobot" / "face_detection_yunet_2023mar.onnx"


def model_path() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class FaceBlurrer:
    """`detector` is anything with OpenCV's FaceDetectorYN `detect(bgr) -> (ok, faces)`; YuNet by default."""

    def __init__(self, width: int, height: int, score: float = 0.7, hold: int = 4, pad: float = 0.35,
                 hand_overlap: float = 0.2, detector=None):
        import cv2

        self.cv2 = cv2
        self.size = (width, height)
        self.hold, self.pad, self.hand_overlap = hold, pad, hand_overlap
        self.detector = detector or cv2.FaceDetectorYN.create(str(model_path()), "", self.size, score_threshold=score,
                                                              nms_threshold=0.3, top_k=50)

    def boxes(self, image: np.ndarray) -> list[tuple[float, float, float, float]]:
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        _, faces = self.detector.detect(bgr)
        return [] if faces is None else [tuple(float(v) for v in f[:4]) for f in faces]  # score already ≥ threshold

    def blur(self, image: np.ndarray, boxes) -> None:
        cv2 = self.cv2
        h, w = image.shape[:2]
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

    def episode(self, images: list[np.ndarray], hands: list[list[tuple]] | None = None) -> dict:
        """Blur faces in place across one episode's frames; returns counts for the report. `hands` gives the wearer's
        hand boxes per frame; a face box that overlaps one is a false detection on a fist or knuckles and is dropped."""
        found, dropped = [], 0
        for k, img in enumerate(images):
            boxes = self.boxes(img)
            if hands:
                keep = [b for b in boxes if overlap(b, hands[k]) < self.hand_overlap]
                dropped += len(boxes) - len(keep)
                boxes = keep
            found.append(boxes)
        blurred = 0
        for k, img in enumerate(images):
            cover = [b for j in range(max(0, k - self.hold), min(len(images), k + self.hold + 1)) for b in found[j]]
            if cover:
                self.blur(img, cover)
                blurred += 1
        return {"frames_with_face": sum(1 for f in found if f), "frames_blurred": blurred,
                "boxes_on_hands_dropped": dropped}


def hand_boxes(kp2d: np.ndarray, valid: np.ndarray, min_score: float = 0.3, grow: float = 0.3) -> list[tuple]:
    """(x, y, w, h) around each valid hand's keypoints, enlarged by `grow` of its size on each side."""
    out = []
    for s in range(len(valid)):
        if not valid[s]:
            continue
        pts = kp2d[s][kp2d[s][:, 2] >= min_score][:, :2]
        if len(pts) < 3:
            continue
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        gw, gh = (x1 - x0) * grow + 10, (y1 - y0) * grow + 10
        out.append((float(x0 - gw), float(y0 - gh), float(x1 - x0 + 2 * gw), float(y1 - y0 + 2 * gh)))
    return out


def overlap(face: tuple, hands: list[tuple]) -> float:
    """Largest share of the face box covered by one hand box."""
    fx, fy, fw, fh = face
    best = 0.0
    for hx, hy, hw, hh in hands:
        ix = max(0.0, min(fx + fw, hx + hw) - max(fx, hx))
        iy = max(0.0, min(fy + fh, hy + hh) - max(fy, hy))
        best = max(best, ix * iy / max(1e-6, fw * fh))
    return best

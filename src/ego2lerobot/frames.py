"""Frame numbers from timestamps, the same for every pass over a video.

Hand detection, export, captions and previews all number a frame by its time: slot i is the frame shown at
i / fps seconds after the stream starts. In a video with a constant frame rate, slot i is simply the i-th decoded
frame. Phones often write a variable rate; there a frame can be late, early or missing. frame_slots then gives
every slot exactly one frame: a slot without a frame of its own shows the previous frame again (as a constant-rate
copy would), and a second frame in the same slot is left out. Since every pass uses this mapping, the hands labelled
in slot i are always the hands in the image stored for slot i.
"""
from __future__ import annotations


def frame_slots(frames, stream, fps: float, first: int = 0, fill: bool = True, counts: dict | None = None):
    """Yield (slot, frame) for the decoded `frames` of `stream`, slots in increasing order from `first` (the decoder may
    start earlier, after a seek). With `fill`, slots without a frame repeat the previous one (or, before the first
    frame, the first one); without it they are left out. `counts`, if given, gets "repeated" and "dropped" totals."""
    origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
    last, previous = None, None
    repeated = dropped = 0
    for frame in frames:
        if frame.pts is None:
            continue
        i = round((float(frame.pts * stream.time_base) - origin) * fps)
        if last is not None and i <= last:
            dropped += 1
            continue
        if fill:
            lo = first if last is None else last + 1
            for j in range(max(lo, first), i):
                repeated += 1
                yield j, previous if previous is not None else frame
        last, previous = i, frame
        if i >= first:
            yield i, frame
        if counts is not None:
            counts["repeated"], counts["dropped"] = repeated, dropped
    if counts is not None:
        counts["repeated"], counts["dropped"] = repeated, dropped


def sample_slots(start: int, end: int, fps: float, out_fps: float) -> list[int]:
    """The source slots kept for an episode [start, end) written at `out_fps`: slot start + round(k · fps / out_fps)
    for k = 0, 1, ..., so that stored frame k shows the moment k / out_fps seconds after the episode starts. With a
    whole step (30 fps → 15 fps) this is every second frame; at 25 fps → 12 fps the step alternates between 2 and 3
    frames rather than drifting by half a second over 15 seconds."""
    out, k = [], 0
    while True:
        i = start + round(k * fps / out_fps)
        if i >= end:
            return out
        out.append(i)
        k += 1

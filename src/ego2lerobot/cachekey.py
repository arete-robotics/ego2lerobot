"""Names of cached detections, tied to what the video holds rather than to its file name alone.

Two videos with the same name (factoryA/clip.mp4 and factoryB/clip.mp4) never share a cache file, a video replaced
by another one under the same name is detected again, and a video that is moved keeps its cache.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

CHUNK = 1 << 20


@lru_cache(maxsize=None)
def _file_print(path: str, size: int, mtime_ns: int) -> bytes:
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(CHUNK))
        if size > 2 * CHUNK:
            f.seek(size - CHUNK)
            h.update(f.read(CHUNK))
    return h.digest()


def fingerprint(*paths, extra: str = "") -> str:
    """Ten hex digits from the size, first and last MiB of each file (None is skipped) and `extra`."""
    h = hashlib.sha1(extra.encode())
    for p in paths:
        if p is None:
            continue
        st = Path(p).stat()
        h.update(_file_print(str(Path(p).resolve()), st.st_size, st.st_mtime_ns))
    return h.hexdigest()[:10]


def legacy_fits(video: str | Path, frames: int, width: int, height: int, fps: float) -> bool:
    """Whether a cache file named by an earlier version (after the file name only) can belong to `video`: same frame
    size (`width` is the full decoded width), frame rate and number of frames."""
    import av

    with av.open(str(video)) as c:
        s = c.streams.video[0]
        return ((s.codec_context.width, s.codec_context.height) == (width, height)
                and abs(float(s.average_rate) - fps) < 1e-6 and s.frames > 0 and s.frames == frames)

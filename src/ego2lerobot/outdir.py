"""Checks made before a command writes a dataset: the output folder, and settings that cannot work.

They run before any detection, so a mistake stops the command at once rather than after hours of work, and before
anything is deleted.
"""
from __future__ import annotations

import shutil
from pathlib import Path


def is_dataset(folder: Path) -> bool:
    return (Path(folder) / "meta" / "info.json").is_file()


def check_output(out: Path, inputs=(), overwrite: bool = False, sources=()) -> None:
    """Stop unless `out` can be written: it must not be, or hold, any of `inputs` (files or folders the command reads),
    must not lie inside any of `sources` (datasets it reads), and may exist only empty, or as a dataset with
    `overwrite`."""
    target = Path(out).resolve()
    for p in inputs:
        if p is None:
            continue
        p = Path(p).resolve()
        if p == target or target in p.parents:
            raise SystemExit(f"--out {out} is or holds an input ({p}); choose another folder")
    for p in sources:
        p = Path(p).resolve()
        if p in target.parents:
            raise SystemExit(f"--out {out} lies inside the dataset it reads ({p}); choose another folder")
    out = Path(out)
    if not out.exists():
        return
    if not out.is_dir():
        raise SystemExit(f"--out {out} is a file")
    if not any(out.iterdir()):
        return
    if not is_dataset(out):
        raise SystemExit(f"{out} exists and is not a LeRobot dataset; remove it yourself or choose another folder")
    if not overwrite:
        raise SystemExit(f"{out} already holds a dataset; add --overwrite to replace it")


def clear_output(out: Path) -> None:
    """Remove the dataset at `out` so that it can be written again. Only an empty folder or a LeRobot dataset is
    removed; anything else raises."""
    out = Path(out)
    if not out.exists():
        return
    if out.is_dir() and any(out.iterdir()) and not is_dataset(out):
        raise ValueError(f"{out} is not a LeRobot dataset; not removing it")
    shutil.rmtree(out)


def check_settings(args) -> None:
    """Values of `run` and `stereo` options that would fail later or give wrong episodes."""
    if args.step < 1:
        raise SystemExit("--step must be 1 or more")
    if args.width < 2 or args.width % 2:
        raise SystemExit("--width must be an even number of pixels (video encoders need even sizes)")
    if args.per_video < 0:
        raise SystemExit("--per-video must be 0 (all) or more")
    if not 0.0 <= args.min_coverage <= 1.0:
        raise SystemExit("--min-coverage is a share of frames, between 0 and 1")
    if args.max_seconds <= 0:
        raise SystemExit("--max-seconds must be more than 0")
    min_seconds = args.min_seconds if args.min_seconds is not None else (2.0 if args.segment == "action" else 3.0)
    if min_seconds <= 0:
        raise SystemExit("--min-seconds must be more than 0")
    if args.max_seconds < 2 * min_seconds:
        # a stretch just over the longest step is split in two; both halves must still reach the shortest
        raise SystemExit(f"--max-seconds ({args.max_seconds:g}) must be at least twice --min-seconds ({min_seconds:g})")


def check_rate(name: str, fps: float, step: int) -> None:
    """Stop if keeping every `step`-th frame of a `fps` video leaves less than one frame per second."""
    if round(fps / step) < 1:
        raise SystemExit(f"{name}: {fps:g} fps with --step {step} leaves less than one frame per second")

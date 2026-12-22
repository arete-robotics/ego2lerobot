"""ego2lerobot: first-person video → LeRobot dataset with hand keypoints, wrist actions and language.

  ego2lerobot run VIDEO [VIDEO ...] --out DATASET [--intrinsics cam.json | --hfov 100 | --camera action-ultrawide] [--caption]
                  [--segment action|fixed]
  ego2lerobot detect VIDEO HANDS.npz
  ego2lerobot prepare VIDEO [VIDEO ...] --out PROXY_DIR [--width 1920 --fps 30]   (4K/60 fps → lighter proxy)
  ego2lerobot qc DATASET                                                          (qc_report.json / .md / .html)
  ego2lerobot robot DATASET --out ROBOT_DATASET [--robot franka|ur5e|so101] [--hands both|left|right]
                    [--render EPISODE]                         (joint actions for robot arms, by inverse kinematics)
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import av

from .cachekey import fingerprint, legacy_fits
from .camera import Camera
from .export import Episode, write_dataset
from .hands import HandTrack, consistent_sides, detect
from .segments import find_segments, find_steps, merge_agreeing, spread
from .signals import grasp_events
from . import stereo_cli


def video_size(video: Path) -> tuple[int, int]:
    with av.open(str(video)) as c:
        s = c.streams.video[0].codec_context
        return s.width, s.height


def camera_for(video: Path, args) -> Camera:
    width, height = video_size(video)
    if args.intrinsics:
        return Camera.from_json(args.intrinsics, width, height)
    if getattr(args, "camera", None):
        return Camera.preset(args.camera, width, height)
    if getattr(args, "fisheye_hfov", None):
        return Camera.from_fisheye_fov(width, height, args.fisheye_hfov)
    return Camera.from_fov(width, height, args.hfov)


def video_fps(video: Path) -> float:
    with av.open(str(video)) as c:
        return float(c.streams.video[0].average_rate)


def track_path(video: Path, cache: Path, view=None) -> Path:
    """The cache file of `video`'s hand detections, named after its content (cachekey.py)."""
    return cache / f"{video.stem}.{fingerprint(video)}{'.' + view.tag if view else ''}.hands.npz"


def cached_track(video: Path, cache: Path, view=None) -> HandTrack:
    path = track_path(video, cache, view)
    if path.exists():
        return HandTrack.load(path)
    legacy = cache / f"{video.stem}{'.' + view.tag if view else ''}.hands.npz"  # named by version 0.1
    if legacy.exists():
        track = HandTrack.load(legacy)
        if legacy_fits(video, len(track.score), track.width, track.height, track.fps):
            track.save(path)
            return track
    track = detect(video, view=view)
    track.save(path)
    print(json.dumps({"video": video.name, **track.summary()}), flush=True)
    return track


def portable(path: Path, base: Path) -> str:
    """`path` relative to `base` when it sits next to it (at most one level up), else the file name only.

    meta/run.json travels with the dataset, so it must not carry absolute local paths (user names, folder names)."""
    rel = os.path.relpath(Path(path).resolve(), Path(base).resolve())
    return Path(path).name if os.path.isabs(rel) or rel.startswith(os.pardir + os.sep + os.pardir) else rel


def events_between(events: dict, start: int, end: int, fps: float) -> list[dict]:
    """Grasp and release events inside [start, end), with times in seconds from `start`."""
    return sorted(({"hand": side, "event": e["event"], "t": round((e["frame"] - start) / fps, 3)}
                   for side, evs in events.items() for e in evs if start <= e["frame"] < end), key=lambda e: e["t"])


def action_steps(video: Path, track: HandTrack, events: dict, captioner, args, min_seconds: float, entry: dict):
    """--segment action: steps that follow the work, each with its first caption (None without --caption, and with
    --step-vocab FILE unless --merge-agreeing needs it).

    Cuts come from find_steps (checked by the captioner). Steps with too little hand in view are dropped. With
    --merge-agreeing, touching neighbours whose first captions agree (same kind of action on the same object) are
    merged and captioned again.
    Adds the candidate cuts ("boundaries") and every step found ("steps") to `entry` for meta/run.json."""
    judge = None
    if captioner:
        def judge(frame, lo, hi):
            return captioner.boundary(video, track, frame, lo, hi)
    steps, entry["boundaries"] = find_steps(track, judge, min_seconds, args.max_seconds, events=events)
    confirmed = sum(bool(d.get("new_step")) for d in entry["boundaries"])
    print(f"{video.name}: {len(entry['boundaries'])} candidate cuts checked, {confirmed} confirmed, {len(steps)} steps",
          flush=True)
    low = [s for s in steps if s.hand_coverage < args.min_coverage]
    steps = [s for s in steps if s.hand_coverage >= args.min_coverage]
    firsts = [None] * len(steps)
    if captioner and needs_first_captions(args):
        from .caption import captions_agree
        firsts = [captioner.caption(video, track, s.start, s.end) for s in steps]
        if args.merge_agreeing:
            steps, firsts, merged = merge_agreeing(steps, firsts, captions_agree, track, args.max_seconds)
            firsts = [captioner.caption(video, track, s.start, s.end) if m else f
                      for s, f, m in zip(steps, firsts, merged)]
            print(f"{video.name}: {sum(merged)} steps merged from neighbours with agreeing captions", flush=True)
    entry["steps"] = [{"start": s.start, "end": s.end, "hand_coverage": s.hand_coverage, "cuts": s.cuts}
                      for s in sorted(low + steps, key=lambda s: s.start)]
    return list(zip(steps, firsts))


def check_inputs(args, videos: list[Path], cache: Path, files=()) -> None:
    """Everything `run` and `stereo` can check before they start: option values, the output folder, frame rates and
    file names (episodes, grasp events and the QC report refer to a video by its name)."""
    from .outdir import check_output, check_rate, check_settings
    check_settings(args)
    names = [v.name for v in videos]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise SystemExit(f"two input videos share the name {twice[0]}; rename one, the dataset refers to videos by name")
    step_vocab = Path(args.step_vocab) if args.step_vocab not in (None, "auto") else None
    check_output(args.out, [*videos, *files, step_vocab, cache], args.overwrite)
    for video in videos:
        check_rate(video.name, video_fps(video), args.step)


def run(args) -> None:
    cache = args.cache or args.out.with_name(args.out.name + "_cache")
    check_inputs(args, args.videos, cache, [args.intrinsics])
    cache.mkdir(parents=True, exist_ok=True)
    action = args.segment == "action"
    min_seconds = args.min_seconds if args.min_seconds is not None else (2.0 if action else 3.0)
    captioner = None
    if args.caption:
        from .caption import Captioner, StepCaptioner
        captioner = (StepCaptioner if action else Captioner)(args.caption_model, backend=args.caption_backend,
                                                             url=args.caption_url)
    typer, vocab = vocab_from_file(args, captioner, action)

    def prepare_video(video):
        camera = camera_for(video, args)
        view = None
        if args.rectify:
            from .rectify import PinholeView
            view = PinholeView(camera, args.rectify)
        track = cached_track(video, cache, view)
        sides = None
        if not args.raw_handedness:
            track, sides = consistent_sides(track)
        events = grasp_events(track)
        entry = {"name": video.name, "path": portable(video, args.out), "track": track_path(video, cache, view).name,
                 "fps": round(track.fps, 3), "camera": asdict(camera)}
        if sides:
            entry["sides"] = sides
        side = video.with_suffix(".source.json")  # written by `ego2lerobot prepare`
        if side.exists():
            src = json.loads(side.read_text())
            entry["original"] = {k: src[k] for k in ("source", "width", "height", "fps", "seconds", "codec") if k in src}
        if action:
            items = action_steps(video, track, events, captioner, args, min_seconds, entry)
        else:
            items = [(seg, None) for seg in find_segments(track, min_seconds, args.max_seconds, min_coverage=args.min_coverage)]
        return camera, track, events, entry, items

    prepared = {}
    if args.step_vocab == "auto":  # all first captions are needed before the list can be built
        prepared = {video: prepare_video(video) for video in args.videos}
        typer, vocab = auto_vocab(captioner, [f for *_, items in prepared.values() for _, f in items], args.out)
    episodes, videos, dropped, grasp = [], [], [], {}
    for video in args.videos:
        camera, track, events, entry, items = prepared.pop(video) if video in prepared else prepare_video(video)
        grasp[video.name] = {"fps": track.fps, **events}
        videos.append(entry)
        if args.per_video:
            items = spread(items, args.per_video)
        for seg, first in items:
            info = {"seconds": round(seg.seconds(track.fps), 2), "hand_coverage": seg.hand_coverage}
            if action:
                info["cuts"] = seg.cuts
            task = args.default_task
            if captioner:
                caption = label_step(captioner, typer, action, video, track, seg, first)
                reason = drop_reason(caption, args.drop_unverified)
                if reason:
                    dropped.append({"video": video.name, "start": seg.start, "end": seg.end, "reason": reason,
                                    "task": caption.get("task")})
                    continue
                task = caption.get("task") or task
                info.update({k: caption[k] for k in CAPTION_KEYS if k in caption})
            info["grasp_events"] = events_between(events, seg.start, seg.end, track.fps)
            episodes.append(Episode(video, camera, track, seg, task.strip(), info))
        print(f"{video.name}: {len(items)} {'steps' if action else 'episodes'}", flush=True)
    written = write_dataset(episodes, args.out, args.repo_id, args.width, args.step, args.preview,
                            blur_faces=args.blur_faces)
    language = language_columns(args)
    write_grasp_events(args.out, grasp)
    from .qc import write_report, write_run_log
    settings = {"segment": args.segment, "min_seconds": min_seconds, "max_seconds": args.max_seconds, "gap_seconds": 1.0,
                "min_coverage": args.min_coverage, "per_video": args.per_video, "step": args.step, "width": args.width,
                "blur_faces": args.blur_faces,
                "rectify": args.rectify, "drop_unverified": args.drop_unverified, "merge_agreeing": args.merge_agreeing,
                "consistent_sides": not args.raw_handedness, "language_columns": language, "output_fps": written["fps"]}
    if vocab:
        settings["step_vocab"] = "auto" if vocab["source"] == "auto" else vocab["file"]
        write_step_vocab(args.out, vocab)
    write_run_log(args.out, settings, videos, dropped, bool(args.caption), args.default_task)
    report = write_report(args.out, cache)
    print(f"QC report: {args.out / 'qc_report.md'} ({report['overall']['flagged_episodes']} episodes with warnings)")


CAPTION_KEYS = ("steps", "object", "objects", "step_type", "verified", "confidence", "check", "caption_problems")


def label_step(captioner, typer, action: bool, video, track, seg, first: dict | None) -> dict:
    """The caption of one step, as `run` and `stereo` make it: with --segment fixed the one-question caption; with
    --step-vocab a type from the list (vocab.StepTyper); otherwise the first caption checked by a second one."""
    if not action:
        return captioner(video, seg.start, seg.end, track.fps)
    if typer:
        return typer(video, track, seg.start, seg.end, first)
    if first["task"] == "idle":
        return first
    return captioner.verify(video, track, seg.start, seg.end, first)


def drop_reason(caption: dict, drop_unverified: bool) -> str | None:
    if caption.get("task", "").strip().lower() == "idle":
        return "caption said idle"
    if drop_unverified and caption.get("verified") is False:
        return "caption not verified"
    return None


def vocab_from_file(args, captioner, action: bool):
    """(StepTyper, metadata) for --step-vocab FILE; (None, None) without it or with auto (built after the steps)."""
    if args.step_vocab and not (args.caption and action):
        raise SystemExit("--step-vocab needs --caption and --segment action")
    if not args.step_vocab or args.step_vocab == "auto":
        return None, None
    from .vocab import StepTyper, load_vocab
    vocab = {"source": "file", "file": portable(Path(args.step_vocab), args.out), "types": load_vocab(args.step_vocab)}
    if not vocab["types"]:
        raise SystemExit(f"{args.step_vocab}: no step types (one per line)")
    try:
        return StepTyper(captioner, vocab["types"]), vocab
    except ValueError as error:
        raise SystemExit(f"{args.step_vocab}: {error}")


def needs_first_captions(args) -> bool:
    """Steps need a free first caption unless every step is typed from a --step-vocab FILE (and none are merged)."""
    vocab_file = getattr(args, "step_vocab", None) not in (None, "auto")
    return not (vocab_file and not args.merge_agreeing)


def language_columns(args) -> dict | bool:
    """Sub-steps in LeRobot's language columns (language.py), unless --no-language-columns."""
    if args.no_language_columns:
        return False
    from .language import write_language
    done = write_language(args.out)
    if "skipped" in done:
        print(f"language columns not written: {done['skipped']}", flush=True)
    return done


def vocab_path(out: Path) -> Path:
    """Where --step-vocab auto saves the list it built: next to the dataset, so that a re-run does not delete it."""
    return out.with_name(out.name + "_step_vocab.txt")


def auto_vocab(captioner, firsts: list, out: Path):
    """--step-vocab auto: (StepTyper or None, metadata) from the first captions of every step of every video."""
    from .vocab import StepTyper, build_vocab, save_vocab
    built = build_vocab(captioner, firsts)
    path = vocab_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_vocab(path, built["types"], [f"Step types built by --step-vocab auto from {len(built['captions'])} step captions.",
                                      "Edit (one imperative step type per line) and re-run with --step-vocab FILE."])
    if built["types"]:
        print(f"step vocabulary ({len(built['types'])} types) saved to {path}:", *built["types"], sep="\n  ", flush=True)
    else:
        print("step vocabulary: no step type passed the checks; using free captions", flush=True)
    vocab = {"source": "auto", "file": path.name, **built}
    return (StepTyper(captioner, built["types"]) if built["types"] else None), vocab


def write_step_vocab(dataset: Path, vocab: dict) -> None:
    """meta/step_vocab.json: the list of step types, whether it was used, and how many delivered episodes have each."""
    from .vocab import episodes_per_type
    episodes = json.loads((dataset / "meta" / "episodes_info.json").read_text())
    active = bool(vocab["types"])
    if active:
        about = ("Closed list of step types. In meta/episodes_info.json, step_type is the 1-based number of an "
                 "episode's type in `types` (its task is that type's text), or 0 when neither of the model's two picks "
                 "chose a listed type (its task is \"other\"). verified is true when both picks chose the same type. "
                 "No task is free text, unless a reviewer renamed it with `ego2lerobot relabel` (then it has no "
                 "step_type and is counted in episodes_without_type).")
    else:
        about = ("--step-vocab auto built no list (see fallback_reason), so the steps kept their free captions and "
                 "have no step_type.")
    (dataset / "meta" / "step_vocab.json").write_text(json.dumps(
        {"about": about, "active": active, **vocab, "episodes_per_type": episodes_per_type(episodes, len(vocab["types"])),
         "episodes_without_type": sum(e.get("step_type") is None for e in episodes)}, indent=1, ensure_ascii=False))


def write_grasp_events(dataset: Path, grasp: dict) -> None:
    """meta/grasp_events.json: per video and hand, when the hand closes (grasp) and opens (release)."""
    from . import signals
    about = ("Per hand, frames where the grip closes (grasp) or opens (release). Grip aperture = thumb-tip to index-tip "
             "distance / palm length from MediaPipe's metric hand shape; closed below `close`, open above `open`, a state "
             "must last `min_state_s`; no event is emitted across a gap longer than `max_gap_s` without the hand. "
             "Frames and times refer to the source video.")
    (dataset / "meta" / "grasp_events.json").write_text(json.dumps(
        {"about": about, "thresholds": {"close": signals.CLOSE, "open": signals.OPEN, "min_state_s": signals.MIN_STATE_S,
                                        "max_gap_s": signals.MAX_GAP_S}, "videos": grasp}, indent=1))


def robot(args) -> None:
    """`ego2lerobot robot`: episode numbers are checked first, then the conversion, then the replays. Episode numbers
    in --episodes and --render are those of the source dataset."""
    from .robot_dataset import convert
    total = json.loads((args.dataset / "meta" / "info.json").read_text())["total_episodes"]
    wrong = [e for e in args.episodes or [] if not 0 <= e < total]
    if wrong:
        raise SystemExit(f"--episodes: {args.dataset} has episodes 0 to {total - 1}, not {', '.join(map(str, wrong))}")
    chosen = sorted(set(args.episodes)) if args.episodes else list(range(total))
    wrong = [e for e in args.render or [] if e not in chosen]
    if wrong:
        raise SystemExit(f"--render: episode {', '.join(map(str, wrong))} is not among "
                         + ("--episodes" if args.episodes else f"the episodes of {args.dataset} (0 to {total - 1})"))
    convert(args.dataset, args.out, args.robot, args.hands, args.pitch, args.orientation, args.episodes, args.overwrite)
    if args.render:
        from .robot_render import render_episode
        for e in args.render:
            print(render_episode(args.out, chosen.index(e), args.out.parent / f"{args.out.name}_replay" / f"{e}.mp4"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ego2lerobot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="videos → LeRobot dataset")
    r.add_argument("videos", nargs="+", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--overwrite", action="store_true", help="replace the dataset already at --out")
    r.add_argument("--repo-id", default="local/ego2lerobot")
    cam = r.add_mutually_exclusive_group()
    cam.add_argument("--intrinsics", type=Path, help="JSON with fx fy cx cy (and model fisheye + k1–k4)")
    cam.add_argument("--hfov", type=float, default=100.0, help="horizontal field of view when uncalibrated (default 100°)")
    cam.add_argument("--camera", choices=["action-ultrawide"], help="nominal lens preset for an uncalibrated camera (see camera.PRESETS)")
    cam.add_argument("--fisheye-hfov", type=float, help="uncalibrated fisheye: nominal equidistant lens with this horizontal FOV")
    r.add_argument("--rectify", type=float, nargs="?", const=105.0,
                   help="fisheye only: detect hands on a pinhole view of this horizontal FOV (default 105°), map back")
    r.add_argument("--caption", action="store_true", help="instructions from Qwen3-VL (see --caption-backend)")
    r.add_argument("--caption-backend", default="auto", choices=["auto", "mlx", "transformers", "openai"],
                   help="auto: openai if --caption-url is given, else mlx on Apple silicon, else transformers")
    r.add_argument("--caption-url", help="OpenAI-compatible server, e.g. http://localhost:8000/v1 (vLLM); frames of each step are sent to it "
                        "unblurred, and its key is read from EGO2LEROBOT_CAPTION_API_KEY")
    r.add_argument("--caption-model", help="model id (default depends on the backend; see caption.DEFAULT_MODELS)")
    r.add_argument("--default-task", default="manipulate objects with the hands")
    r.add_argument("--segment", choices=["action", "fixed"], default="action",
                   help="action: cut at action boundaries (hand signals checked by the captioner, or signals alone "
                        "without --caption); fixed: the earlier equal splits and one-question captions, to reproduce "
                        "datasets made before sub-steps")
    r.add_argument("--min-seconds", type=float, help="shortest step (default 2 s with --segment action, 3 s with fixed)")
    r.add_argument("--max-seconds", type=float, default=15.0, help="longest step; longer ones are split")
    r.add_argument("--merge-agreeing", action="store_true",
                   help="merge touching steps whose captions agree (fewer, longer steps; on the evaluation clips this "
                        "cost recall and caption accuracy, so it is off by default)")
    r.add_argument("--step-vocab", metavar="FILE|auto",
                   help="label each step with one type from a closed list instead of a free caption: a text file, one "
                        "imperative step type per line, or 'auto' to build the list from the video (saved as "
                        "OUT_step_vocab.txt); needs --caption")
    r.add_argument("--drop-unverified", action="store_true",
                   help="leave out steps whose caption fails verification (default: keep them, marked verified: false)")
    r.add_argument("--min-coverage", type=float, default=0.7, help="share of frames that must show a hand")
    r.add_argument("--per-video", type=int, default=0, help="keep at most N episodes per video, spread out (0 = all)")
    r.add_argument("--width", type=int, default=640)
    r.add_argument("--step", type=int, default=2,
                   help="divide the frame rate by N, rounded to whole frames per second (2: 30 → 15 fps, 25 → 12 fps; "
                        "frames are picked by time, so motion keeps its speed)")
    r.add_argument("--preview", type=Path, help="folder for preview videos with the hand skeleton drawn")
    r.add_argument("--blur-faces", action="store_true",
                   help="blur faces (YuNet, MIT) in the delivered and preview frames; labels come from the original video")
    r.add_argument("--raw-handedness", action="store_true",
                   help="keep MediaPipe's left/right label of every frame; by default each tracked hand gets one label "
                        "from its own frames and, when both hands are in view, from which side its forearm is on")
    r.add_argument("--no-language-columns", action="store_true",
                   help="leave out LeRobot's language_persistent and language_events columns (sub-steps as subtask "
                        "rows); LeRobot versions without them cannot load a dataset that has them")
    r.add_argument("--cache", type=Path, help="where hand detections are kept (default: OUT_cache)")

    d = sub.add_parser("detect", help="hand detections for one video")
    d.add_argument("video", type=Path)
    d.add_argument("out", type=Path)
    stereo_cli.add_parser(sub)

    p = sub.add_parser("prepare", help="downscaled, frame-rate-reduced proxies of large videos (e.g. 4K at 60 fps)")
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True, help="folder for PROXY.mp4 and PROXY.source.json")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--fps", type=float, default=30.0, help="keep every k-th frame so the rate is about this")

    q = sub.add_parser("qc", help="quality report for a dataset written by run")
    q.add_argument("dataset", type=Path)
    q.add_argument("--cache", type=Path, help="hand detections (default: DATASET_cache)")

    from . import relabel as relabel_cli
    from . import verify as verify_cli
    verify_cli.add_parser(sub)
    relabel_cli.add_parser(sub)

    b = sub.add_parser("robot", help="robot version of a dataset written by run: joint states and actions by IK")
    b.add_argument("dataset", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--robot", choices=["franka", "ur5e", "so101"], default="franka",
                   help="Franka Panda, UR5e or SO-101, from MuJoCo Menagerie (fetched once to ~/.cache/ego2lerobot)")
    b.add_argument("--hands", choices=["both", "left", "right"], default="both",
                   help="both: two arms side by side; left or right: one arm")
    b.add_argument("--orientation", choices=["topdown", "hand"], default="topdown",
                   help="topdown: the gripper points down and turns with the hand; hand: it copies the hand's whole "
                        "orientation (labels from one camera do not give it reliably)")
    b.add_argument("--pitch", type=float, default=45.0, help="how far the head camera looks down, degrees")
    b.add_argument("--overwrite", action="store_true", help="replace the dataset already at --out")
    b.add_argument("--episodes", type=int, nargs="+",
                   help="only these episodes (a quick look): OUT is a dataset of just those, numbered from 0")
    b.add_argument("--render", type=int, nargs="+", metavar="EPISODE",
                   help="also write OUT_replay/EPISODE.mp4: the ego video beside the arms replaying it")

    args = ap.parse_args(argv)
    if args.cmd == "stereo":
        return stereo_cli.run(args)
    if args.cmd == "verify":
        return verify_cli.run(args)
    if args.cmd == "relabel":
        return relabel_cli.run(args)
    if args.cmd == "robot":
        return robot(args)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "prepare":
        from .prepare import prepare
        for video in args.videos:
            print(json.dumps(prepare(video, args.out / f"{video.stem}.mp4", args.width, args.fps)), flush=True)
    elif args.cmd == "qc":
        from .qc import write_report
        report = write_report(args.dataset, args.cache)
        print(json.dumps(report["overall"]))
    else:
        track = detect(args.video)
        track.save(args.out)
        print(json.dumps(track.summary()))


if __name__ == "__main__":
    main()

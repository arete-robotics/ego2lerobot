# Changelog

## 1.0.0 (2026-12-14)

The first release on PyPI. It covers everything since 0.1.0. Commit ids are in brackets.

### New

- **Sub-steps at action boundaries.** `run` now cuts each stretch with hands in view where an action changes. Candidate
  cuts come from the hand signals: grasp and release, a hand entering or leaving the view, wrist pauses, the hands
  meeting or parting. With `--caption` the model looks at the frames around each candidate and confirms or rejects
  it; without it, a cut needs two signals agreeing. Steps last from `--min-seconds` (2 s) to `--max-seconds` (15 s).
  (19a8c28, b4cff9e)
- **Grasp and release events** per hand, from the grip aperture with hysteresis and a 0.3 s minimum. Each episode
  lists its events and `meta/grasp_events.json` has the timeline of the whole video. (19a8c28)
- **Checked step captions.** Each step is captioned a second time from other moments of the step. If the two answers
  disagree on the action or the object, the step is kept with `verified: false`; `--drop-unverified` leaves it out.
  `--merge-agreeing` joins touching steps whose captions agree; it is off by default because it joined different
  actions on the evaluation clips. (1f88d2e, d6deb6c, 6410a3c, 33c3861)
- **Step types.** `--step-vocab FILE` labels each step with one entry of a closed list; `--step-vocab auto` builds the
  list from the video first. Two picks from different moments, with the list rotated between them, must agree for a
  step to count as verified. No step gets a free text type: a step that matches none is `other`. (1ef4c37, b2dcf40,
  402bf8b)
- **LeRobot language columns.** Each sub-step is written to `language_persistent` as a `subtask` row, in the layout of
  LeRobot's `lerobot-annotate`; `language_events` is empty. (fedbe49)
- **One left/right label per tracked hand.** Detections are linked frame to frame, and each tracked hand keeps one
  label, taken from its own frames and from which side its forearm is on. Two hands in view never share a label.
  (f1e561a)
- **Face blurring.** `--blur-faces` blurs faces in the delivered frames and previews with YuNet (MIT). Boxes are
  enlarged and held for four frames on each side, and boxes on the wearer's hands are ignored. Hands are detected on
  the original video, so the labels do not change. (2bf9d15) In the Python API, `FaceBlurrer` can also run MediaPipe
  BlazeFace full range and YuNet on a 2x upscale for small faces, keep the wearer's hands sharp inside blurred boxes,
  and blur boxes from a manual review. This is the setup used for Egocentric-10K Actions 3.0. (6810852)
- **Stereo.** `ego2lerobot stereo` triangulates both hands from a calibrated head-mounted pair, with epipolar,
  reprojection, depth and palm-size checks (`--max-epipolar`, `--max-reprojection`, `--max-depth`). Side-by-side files
  work with `--sbs`. (9ece809, 65b698b, b978a1d, c5c69cb)
  - Sub-steps, grasp events, captions and step types work as in `run`, on the measured 3D wrists and grip.
    (e14ec91, 26a8a65, 1064fee, 402bf8b)
  - Finger joint angles from the triangulated joints: 15 bend angles, 4 spread angles and a closure value per hand.
    (f480a5a)
  - `--head-pose`: head pose by stereo visual odometry, hands in a world frame, and `odometry.fit_distortion` to
    measure one radial lens term from the footage. (80cf041)
  - Hands the two views cannot match are placed from their own measured shape in a nearby frame, marked
    `kp3d_status` 3; `--no-fill` turns this off. (9fb2db3)
  - A *Stereo triangulation* section in the QC report. (6e8b2d1, b10919e)
  - `--rtmpose` adds RTMPose-m as a second hand model. It is off by default because its weights were trained on
    research-only data. (9ece809, b978a1d)
- **Robot arms.** `ego2lerobot robot` turns a dataset written by `run` into joint states and actions for Franka Panda,
  UR5e or SO-101 arms, one per hand, by inverse kinematics in MuJoCo on Menagerie models at a pinned commit. Joints
  never move faster than the maker's speed limit. `--render` writes the ego video beside the arms replaying it.
  Install with the `robot` extra. On all 1,807 episodes of Egocentric-10K Actions 3.0, the arm reached the target in
  87% (Franka), 95% (UR5e) and 92% (SO-101) of the arm-frames with a hand in view. (55ddc86, 41b0bad, a9e34c6)
- **`ego2lerobot verify`** checks video and IMU files against a spec sheet (`--claim`), finds repeated footage, and
  checks that the rows of a stereo pair line up. (72660e4, 6e0fa83, c5c69cb)
- **`ego2lerobot relabel`** applies reviewed step names to a dataset; the QC report shows them as set by a reviewer.
  (1292801, f9e8917, 3b17fac)
- **QC report.** Every run writes `qc_report.md`, `.json` and `.html`: detection rate per hand, wrist jitter (with its
  depth part), step lengths, dropped segments with reasons, caption coverage and verification, unusable time ranges.
  `ego2lerobot qc DATASET` rebuilds it. (0238033, a4786ba, ba4a897, 526f578)
- **`ego2lerobot prepare`** makes lighter proxies of 4K or 60 fps video. `--camera action-ultrawide` is a nominal
  fisheye preset for uncalibrated ultra-wide cameras, and `--rectify` detects hands on a rectilinear view of a fisheye
  frame. (0238033, c8647b1, ba4a897)
- **Caption backends.** MLX on Apple silicon, Hugging Face transformers on an NVIDIA GPU (run end to end on an
  RTX 4090, including pre-quantized 4-bit checkpoints), or any OpenAI-compatible server such as vLLM through
  `--caption-url`. (0238033, b318cce, 172a620, 9d18243) A server's key is read from `EGO2LEROBOT_CAPTION_API_KEY`;
  the frames sent to it are cut from the original video, so they are not blurred. (8c62433)
- **Filming advice** for chest-mounted cameras in `docs/capture_advice.md`. (32d886a)

### Changed

- Needs Python 3.12 or newer and LeRobot 0.7 or newer. On Python 3.11, pip picked LeRobot 0.4.4, and `run` hung while
  writing the video. (61339ba) The `robot` extra needs MuJoCo 3.3 or newer: `robot --render` fails on 3.2. (2f53d69)
- `run` cuts at action boundaries by default. `--segment fixed` reproduces datasets made with 0.1.0. (19a8c28)
- Datasets have the two language columns by default. Loading them needs a LeRobot version that knows them (we tested
  0.7); `--no-language-columns` leaves them out. (fedbe49)
- Hand labels come from the tracked hand, not from each frame. `--raw-handedness` keeps MediaPipe's label of every
  frame. (f1e561a)
- Preview videos are encoded with OpenH264 (BSD) when it is available, instead of x264 (GPL). (34bf921, 4111291)
- Links and the publisher name point to Arete Robotics. (119eda4, 7944e53, 0579102)
- The package version is read from `ego2lerobot/__init__.py`, so the package and the QC report agree. (01c4888)
- `run`, `stereo` and `robot` write only into a new or empty `--out`. `--overwrite` replaces a dataset written
  before; a folder that holds the input videos, or that is not a LeRobot dataset, is never removed. Before, an existing
  `--out` was deleted whatever it held. (e9f2d8c)
- Settings that cannot work stop the command before any work: `--step` under 1, an odd `--width`, a negative
  `--per-video`, `--min-coverage` outside 0 to 1, `--max-seconds` under twice `--min-seconds`. (e9f2d8c)
- Hand track caches are named by the video's content, so two videos with one file name in different folders no
  longer share a cache. Caches made by 0.1.0 are still used when their size and frame rate fit. (e9f2d8c)

### Fixed

- The quantiles in `meta/stats.json` (q01, q10, q50, q90, q99) are taken over all frames. LeRobot combines each
  episode's quantiles: 0.4 to 0.6 average them, 0.7 keeps the lowest and the highest. Neither is a quantile of the
  dataset, so quantile normalisation was off: on the 211-episode sample, 41% of frames fell outside the averaged q01
  to q99 of the right hand's height. This applies to `run`, `stereo`, `robot` and `relabel`. min, max, mean, std and
  count are unchanged. (9b85e89)
- On macOS, dataset videos are written as H.264 (PyAV's default H.264 encoder, x264) instead of LeRobot's default
  AV1. SVT-AV1 in PyAV's wheels can crash the process on macOS when an encoder is freed: three of seven test runs
  stopped with SIGTRAP. Other systems keep LeRobot's default. (dfa56f2)
- `prepare` kept the source's time base on proxy frames, so frames of 60 fps phone video collapsed onto one
  timestamp. (c8647b1)
- `--step-vocab auto` creates the dataset's parent folder before saving the list. (b2dcf40)
- Frames are matched by their timestamps. In video with a variable frame rate, hand labels were written next to the
  image of another frame; the stored frame rate is now true to time (25 fps with `--step 2` gives 12 fps without
  speeding up), and `--segment fixed` captions take their frames from the right moment when a video does not start at
  zero. (e9f2d8c)
- Robot datasets with one arm, and `--episodes` subsets, load in LeRobot. `--episodes` writes a complete dataset
  numbered from 0, and `meta/robot.json` lists the source numbers. Statistics come from LeRobot's own functions, and
  each episode is one row group. `--render` takes source episode numbers and finds them in every metadata file.
  (e9f2d8c)
- Episodes shorter than two frames are skipped: LeRobot 0.7.1 could not write their metadata after ten longer ones.
  (e9f2d8c)
- Stereo IMU samples keep full precision, and each episode's IMU window stays inside the episode. (e9f2d8c)
- `relabel` keeps other language annotations, updates the `task_index` statistics, keeps the model's labels as
  `model_*` fields, and writes all files or none, with backups. `meta/step_vocab.json` says when
  `--step-vocab auto` built no list. (3fbfd28)
- Stereo QC: a single hand that the two cameras call by different sides is no longer counted twice, `--segment fixed`
  episodes are no longer reported as dropped, and a hand placed in 3D from the right view alone is no longer counted
  as cut by the border. (5ca4d69)
- `verify` stops on an unknown or repeated `--claim`, says when no readable video backs a video claim, and reports
  the difference of the first timestamps of a stereo pair beside the drift of its frame times. (8c62433)

## 0.1.0 (2026-10-12)

First version, installed from GitHub. MediaPipe hand keypoints, metric 3D hands through pinhole or fisheye
intrinsics, wrist and grip actions, episodes where hands are in view, optional Qwen3-VL instructions, LeRobot v3
export with preview videos. (0ffdab6)

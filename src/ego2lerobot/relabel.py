"""Apply reviewed step names to a dataset written by ego2lerobot: `ego2lerobot relabel DATASET REVIEW.json`.

REVIEW.json: {"relabel": {"EPISODE_INDEX": "new step name", ...}, "source": "human review"}.

Rewrites meta/tasks.parquet; the per-frame task_index and its statistics (per episode in meta/episodes, overall in
meta/stats.json); the `tasks` column of meta/episodes; total_tasks in meta/info.json; meta/episodes_info.json; the
counts in meta/step_vocab.json; and, when the dataset has LeRobot's language columns, the content of the subtask row
ego2lerobot wrote for each renamed episode. Other language rows (for example from lerobot-annotate) and all events are
kept as they are.

Every reviewed episode gets verified: true and label_source. What the model said is kept beside it: model_confidence,
model_check, model_verified and, when the name changed, model_task, model_step_type, model_steps, model_object and
model_objects. A renamed episode's step_type is the number of its new name in the step list, 0 for "other", or none
for a name outside the list.

Every file it changes is first copied to *.orig (once). New versions are written next to the old ones and moved into
place only when all of them are written, so an error leaves the dataset as it was. The QC report is not rebuilt; run
`ego2lerobot qc DATASET` afterwards.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

MODEL_KEYS = ("confidence", "check", "caption_problems")  # what the model said about its own label
RENAMED_KEYS = ("step_type", "steps", "object", "objects")  # what described the model's name, not the reviewer's


def review_entry(e: dict, new: str, source: str, types: list[str] | None) -> bool:
    """Update one meta/episodes_info.json entry for a reviewed name; True if the name changed."""
    from .vocab import OTHER
    if "label_source" not in e and "verified" in e:
        e["model_verified"] = e["verified"]
    for k in MODEL_KEYS:
        if k in e:
            e.setdefault(f"model_{k}", e[k])
            del e[k]
    renamed = new != e["task"]
    if renamed:
        e.setdefault("model_task", e["task"])
        for k in RENAMED_KEYS:
            if k in e:
                e.setdefault(f"model_{k}", e[k])
                del e[k]
        e["task"] = new
        if types is not None:
            if new in types:
                e["step_type"] = types.index(new) + 1
            elif new == OTHER:
                e["step_type"] = 0
    e["label_source"], e["verified"] = source, True
    return renamed


def renamed_rows(rows: list[dict] | None, old: str, new: str, episode: int) -> list[dict] | None:
    """A frame's language_persistent list with ego2lerobot's subtask row `old` renamed `new`; the other rows as
    they were."""
    if not rows:
        return rows
    hits = [r for r in rows if r.get("style") == "subtask" and r.get("role") == "assistant" and r.get("content") == old]
    if len({r.get("timestamp") for r in hits}) > 1:
        raise SystemExit(f"episode {episode}: several subtask rows read {old!r}; rename them with lerobot-annotate")
    return [{**r, "content": new} if r in hits else r for r in rows]


def relabel(dataset: Path, names: dict[int, str], source: str = "human review") -> dict:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .language import PERSISTENT, has_language
    from .lerobot_io import write_data
    from .vocab import episodes_per_type

    dataset = Path(dataset)
    meta = dataset / "meta"
    info_path = meta / "episodes_info.json"
    episodes = json.loads(info_path.read_text())
    unknown = sorted(set(names) - {e["episode_index"] for e in episodes})
    if unknown:
        raise SystemExit(f"no such episodes: {unknown}")
    names = {k: v.strip() for k, v in names.items()}
    blank = sorted(k for k, v in names.items() if not v)
    if blank:
        raise SystemExit(f"empty step name for episode {', '.join(map(str, blank))}")
    vocab_path = meta / "step_vocab.json"
    vocab = json.loads(vocab_path.read_text()) if vocab_path.exists() else None
    types = vocab["types"] if vocab and vocab.get("types") else None
    old_task = {e["episode_index"]: e["task"] for e in episodes}
    changed = {e["episode_index"] for e in episodes
               if e["episode_index"] in names and review_entry(e, names[e["episode_index"]], source, types)}
    tasks = sorted({e["task"] for e in episodes})
    index = {t: k for k, t in enumerate(tasks)}
    by_episode = {e["episode_index"]: e["task"] for e in episodes}
    language = has_language(dataset)

    staged: list[tuple[Path, Path]] = []  # (new version, file it replaces)

    def stage(target: Path) -> Path:
        tmp = target.with_name(target.name + ".relabel-tmp")
        staged.append((tmp, target))
        return tmp

    try:
        lengths: dict[int, int] = {}
        for f in sorted(dataset.glob("data/*/*.parquet")):
            t = pq.read_table(f)
            eps = t.column("episode_index").to_pylist()
            for e in eps:
                lengths[e] = lengths.get(e, 0) + 1
            i = t.schema.get_field_index("task_index")
            t = t.set_column(i, t.schema.field(i), pa.array([index[by_episode[e]] for e in eps],
                                                             type=t.schema.field(i).type))
            if language and changed & set(eps):
                i = t.schema.get_field_index(PERSISTENT)
                rows = [renamed_rows(r, old_task[e], by_episode[e], e) if e in changed else r
                        for e, r in zip(eps, t.column(i).to_pylist())]
                t = t.set_column(i, t.schema.field(i), pa.array(rows, type=t.schema.field(i).type))
            write_data(t, stage(f))

        ep_stats = task_index_stats(lengths, {e: index[by_episode[e]] for e in lengths})
        for f in sorted(dataset.glob("meta/episodes/*/*.parquet")):
            t = pq.read_table(f)
            eps = t.column("episode_index").to_pylist()
            i = t.schema.get_field_index("tasks")
            t = t.set_column(i, t.schema.field(i), pa.array([[by_episode[e]] for e in eps], type=t.schema.field(i).type))
            for k in ep_stats.get(eps[0], {}) if eps else {}:
                name = f"stats/task_index/{k}"
                if name in t.column_names:
                    i = t.schema.get_field_index(name)
                    t = t.set_column(i, t.schema.field(i), pa.array([ep_stats[e][k].tolist() for e in eps],
                                                                     type=t.schema.field(i).type))
            pq.write_table(t, stage(f))

        stats_path = meta / "stats.json"
        if stats_path.exists() and ep_stats:
            stats = json.loads(stats_path.read_text())
            if "task_index" in stats:
                from lerobot.datasets.compute_stats import aggregate_stats
                overall = aggregate_stats([{"task_index": ep_stats[e]} for e in sorted(ep_stats)])["task_index"]
                from .stats import frame_quantiles  # quantiles over all frames, not averaged over episodes
                task_of = {e: index[by_episode[e]] for e in lengths}
                overall.update(frame_quantiles(np.concatenate([np.full(lengths[e], task_of[e]) for e in sorted(lengths)])))
                stats["task_index"] = {k: np.asarray(v).tolist() for k, v in overall.items()}
                stage(stats_path).write_text(json.dumps(stats, indent=4))
        tp = meta / "tasks.parquet"
        pd.DataFrame({"task_index": list(range(len(tasks)))}, index=pd.Index(tasks, name="task")).to_parquet(stage(tp))
        ip = meta / "info.json"
        info = json.loads(ip.read_text())
        info["total_tasks"] = len(tasks)
        stage(ip).write_text(json.dumps(info, indent=4))
        stage(info_path).write_text(json.dumps(episodes, indent=1, ensure_ascii=False))
        if vocab:
            vocab["episodes_per_type"] = episodes_per_type(episodes, len(vocab.get("types", [])))
            vocab["episodes_without_type"] = sum(e.get("step_type") is None for e in episodes)
            stage(vocab_path).write_text(json.dumps(vocab, indent=1, ensure_ascii=False))
        for _, target in staged:
            orig = target.with_name(target.name + ".orig")
            if not orig.exists():
                shutil.copy2(target, orig)
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise
    for tmp, target in staged:
        os.replace(tmp, target)
    return {"episodes": len(episodes), "reviewed": len(names), "renamed": len(changed), "tasks": len(tasks)}


def task_index_stats(lengths: dict[int, int], task_of: dict[int, int]) -> dict:
    """LeRobot's per-episode statistics of the task_index column, after the renumbering."""
    import numpy as np
    from lerobot.datasets.compute_stats import compute_episode_stats
    feature = {"task_index": {"dtype": "int64", "shape": (1,), "names": None}}
    return {e: compute_episode_stats({"task_index": np.full((n, 1), task_of[e], np.int64)}, feature)["task_index"]
            for e, n in lengths.items()}


def add_parser(sub):
    p = sub.add_parser("relabel", help="apply reviewed step names to a dataset")
    p.add_argument("dataset", type=Path)
    p.add_argument("review", type=Path, help='JSON: {"relabel": {"0": "name", ...}, "source": "human review"}')


def run(args) -> int:
    review = json.loads(args.review.read_text())
    out = relabel(args.dataset, {int(k): v for k, v in review["relabel"].items()}, review.get("source", "human review"))
    print(f"{out['reviewed']} episodes reviewed, {out['renamed']} renamed; {out['tasks']} distinct step names. "
          f"Run `ego2lerobot qc {args.dataset}` to update the QC report.")
    return 0

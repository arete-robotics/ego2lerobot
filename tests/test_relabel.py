"""Reviewed step names are written to every place a LeRobot v3 dataset keeps them."""
import json

import pandas as pd
import pytest

from ego2lerobot.relabel import relabel
from test_vocab import clip  # noqa: F401  (fixture)


def tiny_dataset(root):
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["household task"], name="task")).to_parquet(root / "meta" / "tasks.parquet")
    pd.DataFrame({"episode_index": [0, 0, 1, 1, 2], "task_index": [0] * 5, "frame_index": [0, 1, 0, 1, 0]}).to_parquet(
        root / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"episode_index": [0, 1, 2], "tasks": [["household task"]] * 3}).to_parquet(
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({"total_tasks": 1}))
    (root / "meta" / "episodes_info.json").write_text(json.dumps(
        [{"episode_index": i, "task": "household task"} for i in range(3)]))


def test_names_reach_tasks_frames_and_episode_tables(tmp_path):
    tiny_dataset(tmp_path)
    out = relabel(tmp_path, {0: "slice the carrot", 2: "slice the carrot", 1: "household task"})
    assert out == {"episodes": 3, "reviewed": 3, "renamed": 2, "tasks": 2}
    tasks = pd.read_parquet(tmp_path / "meta" / "tasks.parquet")
    frames = pd.read_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet")
    eps = pd.read_parquet(tmp_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    carrot = int(tasks.loc["slice the carrot", "task_index"])
    assert frames.task_index.tolist() == [carrot, carrot, 1 - carrot, 1 - carrot, carrot]
    assert [list(t) for t in eps.tasks] == [["slice the carrot"], ["household task"], ["slice the carrot"]]
    info = json.loads((tmp_path / "meta" / "episodes_info.json").read_text())
    assert info[0]["model_task"] == "household task" and info[0]["verified"] and "model_task" not in info[1]
    assert json.loads((tmp_path / "meta" / "info.json").read_text())["total_tasks"] == 2
    assert (tmp_path / "meta" / "tasks.parquet.orig").exists()


def test_unknown_episode_is_refused(tmp_path):
    tiny_dataset(tmp_path)
    with pytest.raises(SystemExit):
        relabel(tmp_path, {7: "x"})


def test_an_empty_name_is_refused(tmp_path):
    tiny_dataset(tmp_path)
    with pytest.raises(SystemExit, match="empty"):
        relabel(tmp_path, {0: "  "})


def test_an_error_while_writing_leaves_the_dataset_as_it_was(tmp_path, monkeypatch):
    tiny_dataset(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def full_disk(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", full_disk)  # meta/tasks.parquet, after the data files
    with pytest.raises(OSError):
        relabel(tmp_path, {0: "slice the carrot"})
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before  # no half-renamed files, no leftovers


def test_the_model_s_label_is_kept_beside_the_reviewer_s(tmp_path):
    from ego2lerobot.relabel import review_entry
    types = ["fold the flaps", "tape the box"]
    e = {"episode_index": 0, "task": "fold the flaps", "step_type": 1, "verified": False, "confidence": 0.5,
         "check": {"same_type": False}, "object": "flaps"}
    assert review_entry(e, "tape the box", "human review", types)
    assert e["task"] == "tape the box" and e["step_type"] == 2 and e["verified"] and e["label_source"] == "human review"
    assert (e["model_task"], e["model_step_type"], e["model_confidence"], e["model_verified"]) == ("fold the flaps", 1, 0.5, False)
    assert "confidence" not in e and "check" not in e and "object" not in e and e["model_object"] == "flaps"
    review_entry(e, "wipe the table", "second review", types)  # outside the list: no step type; history kept
    assert "step_type" not in e and e["model_task"] == "fold the flaps" and e["model_verified"] is False
    kept = {"episode_index": 1, "task": "tape the box", "step_type": 2, "verified": True, "confidence": 0.9}
    assert not review_entry(kept, "tape the box", "human review", types)  # confirmed as it was
    assert kept["step_type"] == 2 and kept["model_confidence"] == 0.9 and "confidence" not in kept


def test_step_vocab_counts_follow_the_review(tmp_path):
    tiny_dataset(tmp_path)
    (tmp_path / "meta" / "episodes_info.json").write_text(json.dumps(
        [{"episode_index": i, "task": "household task", "step_type": 1} for i in range(3)]))
    (tmp_path / "meta" / "step_vocab.json").write_text(json.dumps({"types": ["household task", "slice the carrot"]}))
    relabel(tmp_path, {0: "slice the carrot", 1: "other", 2: "peel the carrot"})
    vocab = json.loads((tmp_path / "meta" / "step_vocab.json").read_text())
    assert vocab["episodes_per_type"] == {"0": 1, "1": 0, "2": 1} and vocab["episodes_without_type"] == 1


def language_dataset(tmp_path, clip, monkeypatch):
    """Two sub-steps written by `run`, with a plan row and an event added afterwards as lerobot-annotate would."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_steps import FOLD, FOLD2
    from test_vocab import CUT, Picker, run_with
    out, info, _, _ = run_with(tmp_path, clip, monkeypatch, Picker(captions=[FOLD, FOLD2, FOLD2, FOLD], boundary=CUT),
                               "--min-seconds", "1")
    plan = {"role": "assistant", "content": "fold, then crease", "style": "plan", "timestamp": 0.0, "camera": None,
            "tool_calls": None}
    event = {"role": "user", "content": "careful with the corner", "style": "interjection", "camera": None,
             "tool_calls": None}
    f = sorted(out.glob("data/*/*.parquet"))[0]
    t = pq.read_table(f)
    persistent = [rows + [plan] for rows in t.column("language_persistent").to_pylist()]
    events = [[event] if k == 3 else [] for k in range(t.num_rows)]
    for name, rows in (("language_persistent", persistent), ("language_events", events)):
        i = t.schema.get_field_index(name)
        t = t.set_column(i, t.schema.field(i), pa.array(rows, type=t.schema.field(i).type))
    pq.write_table(t, f)
    return out, info, plan, event


def test_relabel_renames_its_own_subtask_row_and_keeps_every_other_annotation(tmp_path, clip, monkeypatch):  # noqa: F811
    import pyarrow.parquet as pq
    pytest.importorskip("lerobot.datasets.language")
    out, info, plan, event = language_dataset(tmp_path, clip, monkeypatch)
    relabel(out, {0: "fold the hand towel"})
    rows = pq.read_table(sorted(out.glob("data/*/*.parquet"))[0]).to_pylist()
    for r in rows:
        subtask = [x["content"] for x in r["language_persistent"] if x["style"] == "subtask"]
        assert subtask == ["fold the hand towel" if r["episode_index"] == 0 else info[1]["task"]]
        assert plan in r["language_persistent"]
    assert [r["language_events"] for r in rows if r["language_events"]] == [[event]]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    assert LeRobotDataset("local/ego2lerobot", root=out)[0]["task"] == "fold the hand towel"


def test_task_index_statistics_follow_the_new_numbers(tmp_path, clip, monkeypatch):  # noqa: F811
    import pyarrow.parquet as pq
    pytest.importorskip("lerobot.datasets.language")
    out, info, _, _ = language_dataset(tmp_path, clip, monkeypatch)
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert stats["task_index"]["max"] == [1]  # two tasks
    relabel(out, {1: info[0]["task"]})  # both episodes now have the first one's name: task_index 0 everywhere
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert stats["task_index"]["max"] == [0] and stats["task_index"]["mean"] == [0.0]
    assert [stats["task_index"][q] for q in ("q01", "q10", "q50", "q90", "q99")] == [[0.0]] * 5
    eps = pq.read_table(sorted(out.glob("meta/episodes/*/*.parquet"))[0]).to_pylist()
    assert [e["stats/task_index/max"] for e in eps] == [[0], [0]]
    assert pq.ParquetFile(sorted(out.glob("data/*/*.parquet"))[0]).metadata.num_row_groups == 2  # one per episode
    from test_stats import assert_quantiles_over_frames
    assert_quantiles_over_frames(out)
    relabel(out, {0: "a new first name"})  # two tasks again, numbered afresh
    assert_quantiles_over_frames(out)

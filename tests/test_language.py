"""Sub-steps in LeRobot's language columns (language.py), read back with LeRobot's own loader and resolver."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("lerobot.datasets.language")

from test_steps import FOLD, FOLD2  # noqa: E402
from test_vocab import CUT, Picker, clip, run_with  # noqa: E402,F401  (clip is a fixture)


def frames_of(out):
    return pq.read_table(sorted(out.glob("data/*/*.parquet"))[0]).to_pylist()


def check_layout(out, info):
    """The columns as lerobot-annotate writes them: one persistent list per episode, the same on each of its frames."""
    from lerobot.datasets.language import column_for_style, language_feature_info, validate_camera_field
    meta = json.loads((out / "meta" / "info.json").read_text())
    expected = json.loads(json.dumps(language_feature_info()))
    assert {k: meta["features"][k] for k in expected} == expected
    tasks = {e["episode_index"]: e["task"] for e in info}
    for f in out.glob("data/*/*.parquet"):
        schema = pq.read_schema(f)
        assert [x.name for x in schema.field("language_persistent").type.value_type] == \
            ["role", "content", "style", "timestamp", "camera", "tool_calls"]
        assert [x.name for x in schema.field("language_events").type.value_type] == \
            ["role", "content", "style", "camera", "tool_calls"]
    first = {}
    for row in frames_of(out):
        first.setdefault(row["episode_index"], row["language_persistent"])
        assert row["language_persistent"] == first[row["episode_index"]] and row["language_events"] == []
    for e, rows in first.items():
        assert rows == [{"role": "assistant", "content": tasks[e], "style": "subtask", "timestamp": 0.0, "camera": None,
                         "tool_calls": None}]
        assert column_for_style(rows[0]["style"]) == "language_persistent"
        validate_camera_field(rows[0]["style"], rows[0]["camera"])


def load_with_lerobot(out):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.language_render import active_at
    ds = LeRobotDataset("local/ego2lerobot", root=out)
    assert ds.meta.has_language_columns
    items = [ds[i] for i in (0, len(ds) // 2, len(ds) - 1)]
    for item in items:
        row = active_at(float(item["timestamp"]), persistent=item["language_persistent"], style="subtask")
        assert row["content"] == item["task"]  # the native subtask and the task LeRobot already had agree
        assert item["language_events"] == []
    return ds


def test_run_writes_each_step_as_a_subtask_row_lerobot_can_read(tmp_path, clip, monkeypatch):  # noqa: F811
    backend = Picker(captions=[FOLD, FOLD2, FOLD2, FOLD], boundary=CUT)
    out, info, run, _ = run_with(tmp_path, clip, monkeypatch, backend, "--min-seconds", "1")
    assert len(info) == 2 and {e["task"] for e in info} == {"fold the towel", "crease the towel in half"}
    check_layout(out, info)
    ds = load_with_lerobot(out)
    assert ds.meta.total_episodes == 2
    assert run["settings"]["language_columns"] == {"episodes_with_subtask": 2, "files": 1}

    # the earlier fields are unchanged: task per frame, meta/tasks.parquet, episodes_info.json
    tasks = pq.read_table(out / "meta" / "tasks.parquet").to_pandas()
    assert sorted(tasks.index) == sorted(e["task"] for e in info)
    assert ds[0]["task"] == info[0]["task"]

    # a reviewer's names reach the subtask rows too
    from ego2lerobot.relabel import relabel
    relabel(out, {0: "fold the hand towel"})
    info = json.loads((out / "meta" / "episodes_info.json").read_text())
    check_layout(out, info)
    assert {r["language_persistent"][0]["content"] for r in frames_of(out) if r["episode_index"] == 0} == \
        {"fold the hand towel"}
    load_with_lerobot(out)


def test_fixed_segments_are_not_sub_steps_and_the_columns_can_be_left_out(tmp_path, clip, monkeypatch):  # noqa: F811
    from ego2lerobot.cli import main
    video, cache = clip
    base = ["run", str(video), "--cache", str(cache), "--hfov", "90", "--width", "64", "--segment", "fixed"]
    main(base + ["--out", str(tmp_path / "fixed")])
    rows = frames_of(tmp_path / "fixed")
    assert rows and all(r["language_persistent"] == [] and r["language_events"] == [] for r in rows)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    assert LeRobotDataset("local/ego2lerobot", root=tmp_path / "fixed")[0]["language_persistent"] == []

    main(base + ["--out", str(tmp_path / "plain"), "--no-language-columns"])
    meta = json.loads((tmp_path / "plain" / "meta" / "info.json").read_text())
    assert "language_persistent" not in meta["features"]
    assert "language_persistent" not in pq.read_schema(sorted((tmp_path / "plain").glob("data/*/*.parquet"))[0]).names
    run = json.loads((tmp_path / "plain" / "meta" / "run.json").read_text())
    assert run["settings"]["language_columns"] is False


def test_without_language_support_the_columns_are_skipped(tmp_path, monkeypatch):
    from ego2lerobot import language
    monkeypatch.setattr(language, "supported", lambda: False)
    assert language.write_language(tmp_path) == {"skipped": "the installed LeRobot has no language columns"}


def test_a_row_starts_at_its_episode_first_frame_and_rewriting_replaces_it(tmp_path):
    import pandas as pd
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta").mkdir()
    pd.DataFrame({"episode_index": [0, 0, 1, 1, 2], "timestamp": np.array([0.0, 0.1, 2.0, 2.1, 0.0], np.float32)}
                 ).to_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet")
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"features": {}}))
    (tmp_path / "meta" / "episodes_info.json").write_text(json.dumps(
        [{"episode_index": 0, "task": "open the box", "cuts": {}}, {"episode_index": 1, "task": "close the box", "cuts": {}},
         {"episode_index": 2, "task": "manipulate objects with the hands"}]))
    from ego2lerobot.language import subtask_row, write_language
    for _ in range(2):  # a second write replaces the rows
        assert write_language(tmp_path) == {"episodes_with_subtask": 2, "files": 1}
        rows = [r["language_persistent"] for r in frames_of(tmp_path)]
        assert rows == [[subtask_row("open the box", 0.0)]] * 2 + [[subtask_row("close the box", 2.0)]] * 2 + [[]]

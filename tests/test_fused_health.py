# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench health`` reports current problems only (issue #291)."""

import json
import pathlib
import sqlite3
import subprocess
import tempfile

from hpcagent_bench import paths
from hpcagent_bench.cluster import fused_health

CLUSTER = paths.ROOT / "hpcagent_bench" / "cluster"


def event(t: str, name_of_event: str, **fields: str) -> dict[str, str]:
    return {"t": f"2026-12-08T{t}+01:00", "job": "9", "event": name_of_event, **fields}


def write_log(log_dir: pathlib.Path, events: list[dict[str, str]], state: dict[str, object] | None = None) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if state is not None:
        (log_dir / "state.json").write_text(json.dumps(state))


def start(
    t: str, name: str, run_id: str, *, attempt: int = 1, nodes: str = "n1", supersedes: str = ""
) -> dict[str, str]:
    return event(
        t, "start", name=name, run_id=run_id, nodes=nodes, attempt=str(attempt), kind="command", supersedes=supersedes
    )


def end(t: str, name: str, run_id: str, status: int, *, note: str = "", nodes: str = "n1") -> dict[str, str]:
    return event(t, "end", name=name, run_id=run_id, status=str(status), note=note, nodes=nodes)


def test_only_a_line_whose_latest_attempt_failed_is_a_failure(tmp_path: pathlib.Path) -> None:
    """A requeued line that then succeeded, a line its fixed copy supersedes, an owner cancel, a claim exit and a
    guard hand-off print no FAIL; the one line whose latest attempt failed prints exactly one."""
    events = [
        start("10:00:00", "requeued", "901"),
        end("10:01:00", "requeued", "901", 1),
        start("10:02:00", "requeued", "902", attempt=2),
        end("10:03:00", "requeued", "902", 0),
        start("10:00:00", "old", "903"),
        end("10:01:00", "old", "903", 1),
        start("10:02:00", "old-fixed", "904", supersedes="old"),
        end("10:04:00", "old-fixed", "904", 0),
        start("10:00:00", "cancelled", "905"),
        end("10:05:00", "cancelled", "905", 143, note="cancelled"),
        start("10:00:00", "claim", "906"),
        end("10:00:01", "claim", "906", 0, note="claimed"),
        start("10:00:00", "guard", "907"),
        end("10:00:01", "guard", "907", 3, note="handed-off"),
        start("10:00:00", "broken", "908"),
        end("10:06:00", "broken", "908", 2),
    ]
    write_log(tmp_path, events)
    problems, summary = fused_health.report(tmp_path, [], [])
    assert [p.level for p in problems] == ["FAIL"], problems
    assert problems[0].text.startswith("broken: attempt 1 (run 908) ended with status 2")
    assert "1 failed" in summary[0] and "1 superseded" in summary[0], summary


def test_a_line_dropped_unstarted_is_a_failure(tmp_path: pathlib.Path) -> None:
    write_log(tmp_path, [event("10:00:00", "dropped", name="wide", reason="too-wide")])
    problems, _ = fused_health.report(tmp_path, [], [])
    assert [p.text for p in problems] == ["wide: never started (too-wide)"]


def test_an_idle_node_while_lines_wait_is_one_warning(tmp_path: pathlib.Path) -> None:
    """n2 freed at 10:00 and n3 never ran while a 3-node line waits: at 10:45 each is one WARN; n1 runs."""
    events = [start("09:59:00", "a", "901", nodes="n1"), start("10:00:00", "b", "902", nodes="n2")]
    events.append(end("10:00:30", "b", "902", 0, nodes="n2"))
    now = fused_health.stamp("2026-12-08T10:45:00")
    running = (fused_health.Running("a", ("n1",), now, False),)
    state = fused_health.State(now, ("n2", "n3"), ("big",), running)
    limits = fused_health.Limits(idle_minutes=30)
    problems = fused_health.idle_problems(events, state, now, limits)
    assert [p.text.split(":")[0] for p in problems] == ["n2", "n3"], problems
    assert fused_health.idle_problems(events, fused_health.State(now, ("n2",), (), running), now, limits) == []


def test_a_stuck_child_is_one_warning() -> None:
    """A command line 90 min in on a node at load 1.0 is stuck; one at load 60, a 10 min old one, a setup line and a
    pool server are not."""
    now = 10_000.0
    runs = {
        name: fused_health.Attempt(name, 1, run_id, node, kind, now - 5400, ())
        for name, run_id, node, kind in (
            ("render", "901", "n1", "command"),
            ("busy", "902", "n2", "command"),
            ("young", "903", "n3", "command"),
            ("agents", "904", "n4", "setup"),
        )
    }
    running = (
        fused_health.Running("render", ("n1",), now - 5400, False),
        fused_health.Running("busy", ("n2",), now - 5400, False),
        fused_health.Running("young", ("n3",), now - 600, False),
        fused_health.Running("agents", ("n4",), now - 5400, False),
        fused_health.Running("srv-1", ("n5",), now - 5400, True),
    )
    loads = {"n1": 1.0, "n2": 60.0, "n3": 1.0, "n4": 0.5, "n5": 0.1}
    state = fused_health.State(now, (), (), running)
    problems = fused_health.stuck_problems(state, runs, loads, now, fused_health.Limits(stuck_minutes=60))
    assert [p.text for p in problems] == ["render: running 90 min at load n1 1.0"]


def test_a_baseline_row_that_fails_validation_is_one_warning(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "canon.db"
    with sqlite3.connect(db) as con:
        con.execute("create table canon (column text, kernel text, validated integer, status text)")
        con.executemany(
            "insert into canon values (?, ?, ?, ?)",
            [("triton", "srad", 0, "ok"), ("triton", "lud", 1, "ok"), ("numba", "lud", 0, "error")],
        )
    problems = fused_health.canon_problems([db])
    assert len(problems) == 1 and "1 triton row(s) failed validation: srad" in problems[0].text, problems


def test_key_errors_are_counted_per_slot_without_key_values(tmp_path: pathlib.Path) -> None:
    node = tmp_path / "exp" / "901" / "agents" / "node-0"
    node.mkdir(parents=True)
    (node / "litellm-k0.log").write_text("    raise RateLimitError(\n" * 3)
    (node / "litellm-k1.log").write_text("    raise AuthenticationError(\nkey=secret\n")
    dirs = fused_health.run_dirs([tmp_path], ["901"])
    texts = [f"{p.level} {p.text}" for p in fused_health.key_problems(dirs)]
    assert texts == ["WARN run 901 key slot k0: 3 rate-limit error(s)", "FAIL run 901 key slot k1: 1 auth error(s)"]
    assert not any("secret" in text for text in texts)


def test_the_launcher_records_attempts_notes_and_state(tmp_path: pathlib.Path) -> None:
    """End to end through launch_fused.sbatch: a line that writes `claimed` to its note file and exits 1 is no
    failure, a line that fails plainly is one, and state.json ends with nothing running."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "scontrol").write_text("#!/bin/bash\nprintf 'n%s\\n' 1 2\n")
    (bin_dir / "squeue").write_text("#!/bin/bash\necho 4102444800\n")
    for tool in ("scontrol", "squeue"):
        (bin_dir / tool).chmod(0o755)
    claim = tmp_path / "claim.sh"
    claim.write_text('echo claimed >"$FUSED_NOTE_FILE"\nexit 1\n')
    instances = tmp_path / "instances.txt"
    instances.write_text(f"claim 1 {tmp_path} -- bash {claim}\nbroken 1 {tmp_path} -- false\n")
    subprocess.run(
        ["bash", str(CLUSTER / "launch_fused.sbatch"), str(instances)],
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "SLURM_JOB_ID": "9",
            "SLURM_JOB_NODELIST": "n[1-2]",
            "FUSED_POLL_SECONDS": "0.1",
            "FUSED_RELEASE_GRACE_SECONDS": "0",
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    logs = tmp_path / "logs"
    problems, _ = fused_health.report(logs, [], [])
    assert [p.text.split(":")[0] for p in problems] == ["broken"], problems
    ends = {e["name"]: e for e in fused_health.read_events(logs) if e["event"] == "end"}
    assert ends["claim"]["note"] == "claimed" and ends["claim"]["status"] == "1"
    state = fused_health.read_state(logs)
    assert state.running == () and state.queued == ()


if __name__ == "__main__":
    for test in (
        test_only_a_line_whose_latest_attempt_failed_is_a_failure,
        test_a_line_dropped_unstarted_is_a_failure,
        test_an_idle_node_while_lines_wait_is_one_warning,
        test_a_baseline_row_that_fails_validation_is_one_warning,
        test_key_errors_are_counted_per_slot_without_key_values,
        test_the_launcher_records_attempts_notes_and_state,
    ):
        with tempfile.TemporaryDirectory() as scratch:
            test(pathlib.Path(scratch))
    test_a_stuck_child_is_one_warning()
    print("ok")

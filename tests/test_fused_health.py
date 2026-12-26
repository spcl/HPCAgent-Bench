# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench health`` reports current problems only (issue #291)."""

import json
import pathlib
import sqlite3
import subprocess
import sys

import pytest

from hpcagent_bench import paths
from hpcagent_bench.cluster import fused_health
from hpcagent_bench.launch import fused, model, slurm


def event(t: str, name_of_event: str, **fields: str) -> dict[str, str]:
    return {"t": f"2026-12-08T{t}+01:00", "job": "9", "event": name_of_event, **fields}


def write_log(log_dir: pathlib.Path, events: list[dict[str, str]], state: dict[str, object] | None = None) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if state is not None:
        (log_dir / "state.json").write_text(json.dumps(state))


def state_record(
    t: float, *, free: str = "", queued: tuple[str, ...] = (), running: tuple[str, ...] = ()
) -> dict[str, object]:
    """state.json as ``write_state`` writes it; each name of ``running`` runs on n1 since ``t``."""
    runs = [
        {"name": n, "run_id": "901", "nodes": "n1", "since": int(t), "attempt": 1, "server": False} for n in running
    ]
    return {"t": int(t), "job": "9", "hold": False, "free": free, "queued": list(queued), "running": runs}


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
    assert [p.level for p in problems if p.level == "FAIL"] == ["FAIL"], problems
    assert next(p for p in problems if p.level == "FAIL").text.startswith(
        "broken: attempt 1 (run 908) ended with status 2"
    )
    assert "1 failed" in summary[0] and "1 superseded" in summary[0], summary


# Reproducer (never remove): `health` exited 1 for every healthy job, since the checks it skipped are warnings, and named
# no failure for a folder no launcher had written to (fused_health.main)
def test_health_exits_1_for_a_failure_and_not_for_a_warning(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_log(tmp_path / "logs", [start("10:00:00", "a", "901"), end("10:01:00", "a", "901", 0)])
    assert fused_health.main([str(tmp_path / "logs")]) == 0
    assert "WARN" in capsys.readouterr().out
    assert fused_health.main([str(tmp_path / "typo")]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_line_dropped_unstarted_is_a_failure(tmp_path: pathlib.Path) -> None:
    write_log(tmp_path, [event("10:00:00", "dropped", name="wide", reason="too-wide")])
    problems, _ = fused_health.report(tmp_path, [], [])
    assert [p.text for p in problems if p.level == "FAIL"] == ["wide: never started (too-wide)"]


def test_an_idle_node_while_lines_wait_is_one_warning(tmp_path: pathlib.Path) -> None:
    """n2 freed at 10:00 and n3 never ran while a 3-node line waits: at 10:45 each is one WARN; n1 runs."""
    events = [start("09:59:00", "a", "901", nodes="n1"), start("10:00:00", "b", "902", nodes="n2")]
    events.append(end("10:00:30", "b", "902", 0, nodes="n2"))
    now = fused_health.stamp("2026-12-08T10:45:00+01:00")
    running = (fused_health.Running("a", ("n1",), now, False),)
    state = fused_health.State((("state.json", now),), ("n2", "n3"), ("big",), running)
    limits = fused_health.Limits(idle_minutes=30)
    problems = fused_health.idle_problems(events, state, now, limits)
    assert [p.text.split(":")[0] for p in problems] == ["n2", "n3"], problems
    assert (
        fused_health.idle_problems(
            events, fused_health.State((("state.json", now),), ("n2",), (), running), now, limits
        )
        == []
    )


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
    state = fused_health.State((("state.json", now),), (), (), running)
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
    """End to end through the fused launcher: a line that writes `claimed` to its note file and exits 1 is no
    failure, a line that fails plainly is one, and state.json ends with nothing running."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "scontrol").write_text("#!/bin/bash\nprintf 'n%s\\n' 1 2\n")
    (bin_dir / "squeue").write_text("#!/bin/bash\necho 2100-01-01T00:00:00\n")
    for tool in ("scontrol", "squeue"):
        (bin_dir / tool).chmod(0o755)
    claim = tmp_path / "claim.sh"
    claim.write_text('echo claimed >"$FUSED_NOTE_FILE"\nexit 1\n')
    instances = tmp_path / "instances.txt"
    instances.write_text(
        f"claim 1 {tmp_path} KIND=command -- bash {claim}\nbroken 1 {tmp_path} KIND=command -- false\n"
    )
    config = model.FusedConfig(
        min_left_seconds=3600, poll_seconds=0.1, release_grace_seconds=0, reassign=False, inbox=None
    )
    (tmp_path / fused.CONFIG_NAME).write_text(config.model_dump_json())
    subprocess.run(
        [sys.executable, "-m", "hpcagent_bench.launch", "fused", str(instances)],
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "SCRATCH": str(tmp_path),
            "SLURM_JOB_ID": "9",
            "SLURM_JOB_NODELIST": "n[1-2]",
            "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(paths.EXPERIMENTS_DIR),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    logs = tmp_path / "logs"
    problems, _ = fused_health.report(logs, [], [])
    assert [p.text.split(":")[0] for p in problems if p.level == "FAIL"] == ["broken"], problems
    ends = {e["name"]: e for e in fused_health.read_events(logs) if e["event"] == "end"}
    assert ends["claim"]["note"] == "claimed" and ends["claim"]["status"] == "1"
    state = fused_health.read_state_with_problems(logs)[0]
    assert state.running == () and state.queued == ()


# Reproducer (never remove): a lost server replaced in the same round took the nodes of the pool picked for a second
# server, which then started on fewer nodes than its line names (launch/fused.py reassign)
def test_an_added_server_never_starts_on_fewer_nodes_than_its_line_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "9")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "n[1-2]")
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    for name in ("SLURM_STEP_ID", "FUSED_NODES", "FUSED_FIRST_INDEX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(slurm, "hostnames", lambda nodelist: ["n1", "n2"])
    monkeypatch.setattr(slurm, "job_end_epoch", lambda job: 4102444800)
    monkeypatch.setattr(slurm, "job_nodes", lambda job: ["n1", "n2"])
    monkeypatch.setenv("HPCAGENT_BENCH_EXPERIMENTS_DIR", str(tmp_path))
    monkeypatch.setattr(fused.Launcher, "spawn", lambda launcher, run: None)
    config = model.FusedConfig(
        min_left_seconds=3600, poll_seconds=0.1, release_grace_seconds=0, reassign=True, inbox=None
    )
    (tmp_path / fused.CONFIG_NAME).write_text(config.model_dump_json())
    busy, lost = tmp_path / "busy", tmp_path / "lost"
    (busy / "servers").mkdir(parents=True)
    (busy / "servers" / "901.json").write_text("{}")
    (busy / "runs" / "902" / "pool-demand").mkdir(parents=True)
    (busy / "runs" / "902" / "pool-demand" / "node-0").write_text("5\n")
    launcher = fused.Launcher(tmp_path / "instances")
    for name, nodes, pool in (("wide", 2, busy), ("narrow", 1, lost)):
        launcher.take_server(f"{name} {nodes} {tmp_path} KIND=server SERVE_POOL={pool} -- true")
    line = fused.parse_line(f"user 1 {tmp_path} -- true")
    launcher.runs = [
        fused.Run(line, "wide-1", "901", [], 0, None, server_pool=str(busy)),
        fused.Run(line, "a", "902", [], 0, None, user_pool=str(busy)),
        fused.Run(line, "b", "903", [], 0, None, user_pool=str(lost)),
    ]
    launcher.reassign()
    started = {run.name: run.nodes for run in launcher.runs[3:]}
    assert started == {"narrow-1": ["n1"]}, started
    assert launcher.hold_nodes


def test_stale_state_with_work_is_a_failure(tmp_path: pathlib.Path) -> None:
    """A launcher killed at its time limit left running work in a state.json nobody rewrites: that is a
    FAIL, not an idle/stuck check quietly skipped and a clean exit."""
    now = fused_health.stamp("2026-12-08T10:00:00Z")
    running = (fused_health.Running("a", ("n1",), now - 1200, False),)
    write_log(
        tmp_path,
        [start("09:40:00", "a", "901")],
        state_record(now - 1200, running=("a",)),
    )
    problems, summary = fused_health.report(tmp_path, [], [], now=now)
    assert [p.level for p in problems if p.level == "FAIL"] == ["FAIL"], problems
    assert "launcher died" in next(p for p in problems if p.level == "FAIL").text
    assert len(running) == 1 and "free nodes" not in summary


def test_queued_lines_with_no_running_line_are_a_warning(tmp_path: pathlib.Path) -> None:
    now = fused_health.stamp("2026-12-08T10:00:00Z")
    write_log(tmp_path, [], state_record(now, free="n1", queued=("a", "b")))
    problems, _ = fused_health.report(tmp_path, [], [], now=now)
    assert not [p for p in problems if p.level == "FAIL"], problems
    assert [p.text for p in problems if "queued with no running line" in p.text] == [
        "state.json: 2 line(s) queued with no running line: the launcher is idle"
    ]


def test_degraded_check_inputs_are_warnings_naming_their_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scontrol absent or silent and a missing database each say where the check could
    not run, instead of letting the report claim health."""
    monkeypatch.setattr(fused_health.shutil, "which", lambda _: None)
    assert "scontrol unavailable" in fused_health.node_load_problems(["n1"], {})[0].text
    monkeypatch.setattr(fused_health.shutil, "which", lambda _: "/usr/bin/scontrol")
    assert "gave no CPULoad for n1" in fused_health.node_load_problems(["n1"], {})[0].text
    missing = tmp_path / "missing.db"
    assert str(missing) in fused_health.canon_problems([missing])[0].text


def test_corrupt_json_records_are_reported_not_raised(tmp_path: pathlib.Path) -> None:
    """One torn event or state record must not crash the health check: the record is reported with its source
    and the rest of the log is still read."""
    write_log(tmp_path, [start("10:00:00", "a", "901")], state_record(1))
    with (tmp_path / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")
    (tmp_path / "state.json").write_text("{not json}\n", encoding="utf-8")
    events, event_problems = fused_health.read_events_with_problems(tmp_path)
    state, state_problems = fused_health.read_state_with_problems(tmp_path)
    assert [event["event"] for event in events] == ["start"]
    assert "events.jsonl:2" in event_problems[0].text and "unreadable event" in event_problems[0].text
    assert state == fused_health.State()
    assert "state.json" in state_problems[0].text
    problems, _ = fused_health.report(tmp_path, [], [])
    assert any("unreadable" in p.text for p in problems)
    (tmp_path / "state.json").write_text(json.dumps(state_record(1) | {"gueued": []}), encoding="utf-8")
    assert "gueued" in fused_health.read_state_with_problems(tmp_path)[1][0].text


def test_a_second_launchers_records_are_read_too(tmp_path: pathlib.Path) -> None:
    """A launcher on freed nodes writes its own state/events: a health check that read only the main files
    would miss its failed line."""
    write_log(tmp_path, [event("10:00:00", "dropped", name="second-line", reason="too-wide")])
    (tmp_path / "events.second.jsonl").write_text(
        json.dumps(event("10:01:00", "dropped", name="second-line", reason="too-wide")) + "\n"
    )
    (tmp_path / "state.second.json").write_text(json.dumps(state_record(1)))
    problems, _ = fused_health.report(tmp_path, [], [])
    assert any(p.level == "FAIL" and "second-line" in p.text for p in problems), problems


@pytest.mark.parametrize("dead", ["state.json", "state.second.json"])
def test_a_launcher_that_writes_does_not_hide_a_dead_one(tmp_path: pathlib.Path, dead: str) -> None:
    """Only the main launcher's age was looked at: a second one could die with lines running and `health` said nothing."""
    write_log(tmp_path, [])
    now = 10_000
    for name in ("state.json", "state.second.json"):
        written = now - 1200 if name == dead else now
        (tmp_path / name).write_text(json.dumps(state_record(written, running=(name,))))
    problems, unused_summary = fused_health.report(tmp_path, [], [], now=now)
    assert [p.text.split()[0] for p in problems if p.level == "FAIL"] == [dead]


def test_a_launcher_that_finished_its_lines_is_not_dead(tmp_path: pathlib.Path) -> None:
    write_log(tmp_path, [])
    (tmp_path / "state.json").write_text(json.dumps(state_record(10_000, running=("a",))))
    (tmp_path / "state.second.json").write_text(json.dumps(state_record(1)))
    problems, unused_summary = fused_health.report(tmp_path, [], [], now=10_000)
    assert [p for p in problems if p.level == "FAIL"] == []


def test_stamps_honour_the_timezone_offset() -> None:
    """date -Is writes an offset-bearing stamp while state.json uses epoch: parsing it as local time shifts
    every duration by the launcher's timezone."""
    assert fused_health.stamp("2026-12-08T10:00:00+01:00") == fused_health.stamp("2026-12-08T09:00:00Z")


def test_the_missing_input_warnings_name_the_flags() -> None:
    """The health CLI says that --runs-root and --db are required for the checks that read those sources."""
    import inspect

    from hpcagent_bench.cluster import fused_health as module

    source = inspect.getsource(module.main)
    assert "--runs-root" in source and "required for the key-log" in source
    assert "--db" in source and "required for canon" in source


@pytest.mark.parametrize(
    ("record", "why"),
    [
        ({"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "exploded"}, "event"),
        ({"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "dropped", "reason": "bored"}, "reason"),
        ({"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "dropped"}, "reason"),
        ({"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "start", "kind": "gadget"}, "kind"),
        ({"t": "2026-01-01T00:00:00+00:00", "event": "start"}, "job"),
        ({"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "start", "attempt": 2}, "attempt"),
        ({"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "end", "name": "a", "run_id": "901"}, "status"),
    ],
)
def test_an_event_outside_the_shared_vocabulary_is_a_failure_naming_the_field(
    tmp_path: pathlib.Path, record: dict[str, object], why: str
) -> None:
    """A launcher event the schema does not name is reported, never used; a good line beside it is still read."""
    good = {"t": "2026-01-01T00:00:00+00:00", "job": "9", "event": "queued", "name": "a"}
    (tmp_path / "events.jsonl").write_text(json.dumps(record) + "\n" + json.dumps(good) + "\n", encoding="utf-8")
    events, problems = fused_health.read_events_with_problems(tmp_path)
    assert [event["name"] for event in events] == ["a"]
    assert len(problems) == 1 and "events.jsonl:1" in problems[0].text and why in problems[0].text

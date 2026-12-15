# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The revision's reuse-or-rerun classification (helpers/scripts/revision_reruns.py, experiments/studies/revision.md):
every slot regraded under the final judge is accepted when it passes; owed when its passing answer fails the regrade or
lost its source, when a planted-match kernel has no passing regrade, or when it ran under larger limits and used more
than the one global limit its revision setup is held to (or its usage is not recorded); the agent's own failures are
never owed."""

import contextlib
import json
import pathlib
import sqlite3
import subprocess

import pytest
import yaml

from helpers.scripts import revision_reruns
from hpcagent_bench import paths, spec, tags
from hpcagent_bench.cluster import env_spec, experiment
from hpcagent_bench.harness import denominator, grade_under_worklist, results_db, results_schema
from tests import results_seed

SETUP = results_db.Setup("llr40-qwen38-c", "c", "cpu", study="llr40", model="qwen38")
#: The final-judge regrade's start, and when its final grades were recorded.
SINCE_MS, REGRADED_MS = 1_790_000_000_000, 1_800_000_000_000
#: The one global limit (`common`: 50M consumed tokens, 16 h) and the larger one a November run recorded (120M, 20 h).
OWN, LARGER = (50_000_000, 57_600), (120_000_000, 72_000)


def seed(
    db: pathlib.Path,
    index: int,
    kernel: str,
    *,
    answer: str = "passed",
    source: bool = True,
    final: bool | None = None,
    limits: tuple[int, int] = OWN,
    usage: tuple[int, int] = (1_000_000, 3_600_000),
    setup: results_db.Setup = SETUP,
    ran: dict[str, results_schema.Value] | None = None,
) -> None:
    """One slot of ``kernel``: its episode under ``limits`` with ``usage`` (consumed tokens, wall ms), its last
    submission (``passed``, ``failed`` or ``none``: only a /score), and a final grade since the regrade's start
    that passed (True), failed (False) or none (None); ``ran`` adds columns to the episode's own grade."""
    label = f"{setup.setup}.n0.p{index}.w{index}"
    text = f"int k{index};" if source else None
    if answer == "none":
        results_seed.score(db, label, kernel, 10, 1.0, setup=setup, **(ran or {}))
        submit = 0
    elif answer == "passed":
        submit = results_seed.submission(db, label, kernel, 10, setup=setup, source=text, **(ran or {}))
    else:
        submit = results_seed.grade(
            db, label, kernel, "submit", 10, setup=setup, source=text, build_ok=1, correct=0, **(ran or {})
        )
    if final is not None:
        results_seed.grade(
            db,
            label,
            kernel,
            "final",
            REGRADED_MS,
            setup=setup,
            of_grade_id=submit,
            timing_reduction=grade_under_worklist.FINAL.stamp,
            denominator=denominator.for_kernel(kernel).text,
            status="graded",
            build_ok=1,
            correct=int(final),
        )
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE episodes SET kernel = ?, token_limit = ?, time_limit_s = ?, fresh_input_tokens = ?, wall_ms = ? "
            "WHERE label = ?",
            (kernel, *limits, *usage, label),
        )
        conn.commit()


def paper_db(tmp_path: pathlib.Path) -> pathlib.Path:
    """One slot of every class and reason, the regrade applied."""
    db = tmp_path / "paper.db"
    seed(db, 0, "jacobi_2d", final=True)
    seed(db, 1, "gemm", final=False)
    seed(db, 2, "tsvc_2_s000", source=False)
    seed(db, 3, "seidel_2d")
    seed(db, 4, "fdtd_2d", answer="failed")
    seed(db, 5, "ext_break_capture", answer="none")
    seed(db, 6, "cholesky", final=True, limits=LARGER, usage=(101_000_000, 3_600_000))
    seed(db, 7, "syr2k", final=True, limits=LARGER)
    seed(db, 8, "atax", final=True, limits=LARGER, usage=(0, 0))
    seed(db, 9, "tsvc_2_s332", answer="failed", final=False)
    return db


#: What :func:`paper_db` classifies to, kernel -> (class, reason).
EXPECTED = {
    "jacobi_2d": ("accepted", ""),
    "gemm": ("owed", "failed_regrade"),
    "tsvc_2_s000": ("owed", "no_source"),
    "seidel_2d": ("pending", ""),
    "fdtd_2d": ("unsolved", ""),
    "ext_break_capture": ("owed", "task_changed"),
    "cholesky": ("owed", "limits_exceeded"),
    "syr2k": ("accepted", ""),
    "atax": ("owed", "usage_unknown"),
    "tsvc_2_s332": ("owed", "task_changed"),
}


def test_every_slot_is_classified_from_the_regrade_and_its_own_limits(tmp_path: pathlib.Path) -> None:
    """Pass = accepted, a failed regrade of a passing answer = owed, no source = owed, not yet regraded = pending,
    the agent's own failure = unsolved (never owed), a planted-match kernel without a passing regrade = owed; a slot
    under larger limits is owed when its usage went past its setup's own or is not recorded, else classified as any
    other."""
    db = paper_db(tmp_path)
    slots, unrecorded = revision_reruns.classify(db, SINCE_MS)
    assert {one.kernel: (one.klass, one.reason) for one in slots} == EXPECTED
    assert unrecorded == 0
    # A final grade before the regrade decides nothing.
    later, unused = revision_reruns.classify(db, REGRADED_MS + 1)
    assert {one.kernel: one.klass for one in later}["jacobi_2d"] == "pending"


def test_a_slot_whose_kernel_sizes_moved_since_its_episode_ran_is_owed_whatever_its_regrade(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sizes an episode ran at are its grades' recorded sizes fingerprint, else the manifest's at the commit they
    were graded at (a November grade records no sizes). Unmoved, the slot is classified as any other; moved, it is
    owed as task_changed even when its regrade passed or the agent failed."""
    head = subprocess.run(
        ["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    db = tmp_path / "sizes.db"
    seed(db, 0, "jacobi_2d", final=True, ran={"sizes_hash": spec.sizes_fingerprint("jacobi_2d")})
    seed(db, 1, "gemm", final=True, ran={"sizes_hash": "sizes-before"})
    seed(db, 2, "syr2k", final=True, ran={"commit_sha": head})
    seed(db, 3, "atax", answer="failed", ran={"commit_sha": head})

    def classes() -> dict[str, tuple[str, str]]:
        return {one.kernel: (one.klass, one.reason) for one in revision_reruns.classify(db, SINCE_MS)[0]}

    changed = ("owed", "task_changed")
    assert classes() == {
        "jacobi_2d": ("accepted", ""),
        "gemm": changed,
        "syr2k": ("accepted", ""),
        "atax": ("unsolved", ""),
    }
    monkeypatch.setattr(spec, "sizes_fingerprint", lambda kernel: "sizes-after")  # every manifest resized since HEAD
    assert classes() == dict.fromkeys(("jacobi_2d", "gemm", "syr2k", "atax"), changed)


def test_the_owed_list_holds_only_owed_slots_under_the_setups_own_limits(tmp_path: pathlib.Path) -> None:
    """The reruns launch from the owed list alone: no accepted, unsolved or pending slot is in it, and its command
    stages the setup again under its revision experiment, held to the global limit by LIMITS_CEILING."""
    out = tmp_path / "lists"
    since = "2026-09-21T14:13:20+00:00"  # SINCE_MS
    assert revision_reruns.main(["select", "--db", str(paper_db(tmp_path)), "--since", since, "--out", str(out)]) == 0
    owed = sorted(k for k, (klass, _) in EXPECTED.items() if klass == "owed")
    assert sorted((out / "owed" / f"{SETUP.setup}.txt").read_text().split()) == owed
    assert (out / "owed" / f"{SETUP.setup}.limits.env").read_text() == (
        "AGENT_MAX_TOKENS=50000000\nAGENT_MAX_OUTPUT_TOKENS=12000000\nAGENT_TIMEOUT_SECONDS=57600\n"
        "AGENT_CRASH_ATTEMPTS=4\n"
    )
    (line,) = [json.loads(text) for text in (out / "summary.jsonl").read_text().splitlines()]
    assert line["base"] == "llr40-multi"
    run_file = out / "owed" / f"{SETUP.setup}.yaml"
    assert f"--experiment {run_file}" in line["command"]
    assert run_file.is_file()
    assert yaml.safe_load(run_file.read_text(encoding="utf-8")) == {
        "base": "llr40-multi",
        "kernels": {"file": f"{SETUP.setup}.txt"},
        "models": ["qwen38"],
        "languages": ["c"],
        "packets": ["none"],
        "harnesses": ["claude"],
        "scheduler": {"limits_ceiling": str(out / "owed" / f"{SETUP.setup}.limits.env")},
        "experiment": "llr40",
        "record_study": "llr40",
    }
    assert line["owed"] == {
        "failed_regrade": 1,
        "no_source": 1,
        "task_changed": 2,
        "limits_exceeded": 1,
        "usage_unknown": 1,
    }
    assert "LIMITS_CEILING" not in line["command"]  # the YAML's scheduler.limits_ceiling carries it, not the shell
    env = env_spec.render(f"{line['base']}:qwen38")
    assert (env["AGENT_MAX_TOKENS"], env["AGENT_TIMEOUT_SECONDS"]) == tuple(str(limit) for limit in OWN)


def test_a_generated_rerun_yaml_with_a_slot_2_owed_line_compiles(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot-2 owed line (``gemm 2``) in the generated rerun YAML compiles end to end, from a
    relative ``--out``: the YAML names its sibling owed list by basename, so the compile does not
    join the relative owed directory onto the YAML's own."""
    db = tmp_path / "slot.db"
    seed(db, 0, "gemm", final=False)
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE episodes SET slot = 2 WHERE kernel = 'gemm'")
        conn.commit()
    monkeypatch.chdir(tmp_path)
    since = "2026-09-21T14:13:20+00:00"  # SINCE_MS
    assert revision_reruns.main(["select", "--db", str(db), "--since", since, "--out", "lists"]) == 0
    owed_dir = tmp_path / "lists" / "owed"
    assert (owed_dir / f"{SETUP.setup}.txt").read_text(encoding="utf-8") == "gemm 2\n"
    run_file = owed_dir / f"{SETUP.setup}.yaml"
    doc = yaml.safe_load(run_file.read_text(encoding="utf-8"))
    assert doc["kernels"] == {"file": f"{SETUP.setup}.txt"}
    assert doc["repeat"] == 2
    compiler = experiment.compile_file(
        pathlib.Path("lists") / "owed" / f"{SETUP.setup}.yaml", tmp_path / "launch.sh", tmp_path / "overlay.yaml"
    )
    assert compiler.staged == ("gemm",)
    assert ("repeat", 2) in compiler.pinned


def test_a_reused_studys_owed_and_missing_cells_rerun_under_its_experiment(tmp_path: pathlib.Path) -> None:
    """The llr40 feedback study's first runs are reused: a cell they never reached is owed (``missing``, with
    ``--tag``), and its reruns stage from the experiment that pins the study's protocol under the setup's own name
    and study, so they fill its cells."""
    multi = results_db.Setup(
        "llr40-blind-qwen38-c-multi", "c", "cpu", study="llr-focus40-blind", model="qwen38", tag_version="v"
    )
    db = tmp_path / "v1rc.db"
    own = (120_000_000, 72_000)
    seed(db, 0, "argmax_with_index", final=True, limits=own, setup=multi)
    seed(db, 1, "fuse_diamond", final=False, limits=own, setup=multi)
    out = tmp_path / "lists"
    since = "2026-09-21T14:13:20+00:00"  # SINCE_MS
    args = ["select", "--db", str(db), "--since", since, "--out", str(out), "--tag", "llr-focus40-blind=llr40"]
    assert revision_reruns.main(args) == 0
    tag = tags.kernels_of("llr40")
    owed = (out / "owed" / f"{multi.setup}.txt").read_text().split()
    assert sorted(owed) == sorted(kernel for kernel in tag if kernel != "argmax_with_index")
    (line,) = [json.loads(text) for text in (out / "summary.jsonl").read_text().splitlines()]
    assert line["owed"] == {"failed_regrade": 1, "missing": len(tag) - 2}
    assert line["base"] == "llrblind-multi"
    run_file = out / "owed" / f"{multi.setup}.yaml"
    assert f"--experiment {run_file}" in line["command"]
    assert yaml.safe_load(run_file.read_text(encoding="utf-8")) == {
        "base": "llrblind-multi",
        "kernels": {"file": f"{multi.setup}.txt"},
        "models": ["qwen38"],
        "languages": ["c"],
        "packets": ["none"],
        "harnesses": ["claude"],
        "scheduler": {"limits_ceiling": str(out / "owed" / f"{multi.setup}.limits.env")},
        "experiment": "llr40-blind",
        "record_study": "llr-focus40-blind",
        "setup_suffix": "-multi",
    }
    blind = {"setup": "llr40-blind-qwen38-c-no-score-tool", "model": "qwen38", "language": "c"}
    assert revision_reruns.naming({**blind, "packet": "no-score-tool"}) == ("llr40-blind", "")


def test_a_reused_november_setup_is_held_to_the_global_limit_not_its_recorded_one(tmp_path: pathlib.Path) -> None:
    """A November harness20 episode (recorded under 48M consumed and 20M generated tokens, 16 h) is accepted only when
    its usage stayed within the global limit of its revision experiment (harness: 50M, 12M, 16 h); an llr40 caveman
    episode that recorded no limits is held to it all the same."""
    harness = results_db.Setup(
        "harness20-qwen38-c-miniswe", "c", "cpu", harness="miniswe", study="harness20", model="qwen38"
    )
    caveman = results_db.Setup("llr40-qwen38-c-caveman", "c", "cpu", study="llr40", model="qwen38", packet="caveman")
    db = tmp_path / "nov.db"
    recorded = (48_000_000, 57_600)
    seed(db, 0, "jacobi_2d", final=True, limits=recorded, usage=(11_000_000, 3_600_000), setup=harness)
    seed(db, 1, "gemm", final=True, limits=recorded, usage=(101_000_000, 3_600_000), setup=harness)
    seed(db, 2, "syr2k", final=True, limits=recorded, usage=(1_000_000, 75_600_000), setup=harness)
    seed(db, 3, "fuse_diamond", final=True, usage=(20_000_000, 3_600_000), setup=caveman)
    seed(db, 4, "ext_war_unit", final=True, usage=(120_000_000, 3_600_000), setup=caveman)
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE episodes SET output_token_limit = 20000000 WHERE setup = ?", (harness.setup,))
        conn.execute("UPDATE episodes SET token_limit = NULL, time_limit_s = NULL WHERE setup = ?", (caveman.setup,))
        conn.commit()
    slots, _ = revision_reruns.classify(db, SINCE_MS)
    assert {one.kernel: (one.klass, one.reason) for one in slots} == {
        "jacobi_2d": ("accepted", ""),
        "gemm": ("owed", "limits_exceeded"),
        "syr2k": ("owed", "limits_exceeded"),
        "fuse_diamond": ("accepted", ""),
        "ext_war_unit": ("owed", "limits_exceeded"),
    }
    held = revision_reruns.reused_limits(db)[harness.setup]
    assert (held["token_limit"], held["output_token_limit"], held["time_limit_s"]) == (50_000_000, 12_000_000, 57_600)
    assert revision_reruns.base_for("llr40", caveman.setup) == "llr40-multi"


def test_the_limit_that_ended_an_episode_is_compared_as_a_limit_not_on_usage(tmp_path: pathlib.Path) -> None:
    """A limit that ended an episode (``timeout``: the wall clock, ``budget``: a token limit) counts as the limit it
        ran under: equal to the global one, the episode is within, the teardown after its deadline not counted; smaller,
        it is owed (``limits_smaller``, its own failure included); larger, owed (``limits_exceeded``). A database that
        records no limits takes them from the setup's launch env; without one, the limit that ended it is unknown, while a
    usage past the global limit is still exceeded. Under a limit equal to the global one, its own enforcement decided: a
    last turn past it is no excess."""
    harness = results_db.Setup("harness20-qwen38-c", "c", "cpu", study="harness20", model="qwen38")
    caveman = results_db.Setup("llr40-qwen38-c-caveman", "c", "cpu", study="llr40", model="qwen38", packet="caveman")
    db = tmp_path / "nov.db"
    recorded = (48_000_000, 57_600)
    seed(db, 0, "gemm", final=True, limits=recorded, usage=(49_000_000, 3_600_000), setup=harness)
    seed(db, 1, "bicgstab", answer="failed", limits=(48_000_000, 50_400), usage=(1_000_000, 50_411_108), setup=harness)
    seed(db, 2, "tsvc_2_s311", answer="failed", usage=(1_000_000, 57_647_937), setup=caveman)
    seed(db, 3, "fuse_diamond", final=True, usage=(121_000_000, 3_600_000), setup=caveman)
    seed(db, 4, "jacobi_2d", final=True, limits=OWN, usage=(50_368_033, 3_600_000), setup=harness)
    ended = {"gemm": "budget", "bicgstab": "timeout", "tsvc_2_s311": "timeout", "fuse_diamond": "budget"}
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.executemany("UPDATE episodes SET result = ? WHERE kernel = ?", [(r, k) for k, r in ended.items()])
        conn.execute("UPDATE episodes SET token_limit = NULL, time_limit_s = NULL WHERE setup = ?", (caveman.setup,))
        conn.commit()
    envs = tmp_path / "envs"
    envs.mkdir()
    (envs / f".env.{caveman.setup}").write_text("AGENT_MAX_TOKENS=120000000\nAGENT_TIMEOUT_SECONDS=57600\n")
    slots, _ = revision_reruns.classify(db, SINCE_MS, [envs])
    assert {one.kernel: (one.klass, one.reason) for one in slots} == {
        "gemm": ("owed", "limits_smaller"),
        "bicgstab": ("owed", "limits_smaller"),
        "tsvc_2_s311": ("unsolved", ""),
        "fuse_diamond": ("owed", "limits_exceeded"),
        "jacobi_2d": ("accepted", ""),
    }
    slots, _ = revision_reruns.classify(db, SINCE_MS)
    assert {one.kernel: one.reason for one in slots if one.setup == caveman.setup} == {
        "tsvc_2_s311": "usage_unknown",
        "fuse_diamond": "limits_exceeded",
    }


def test_hold_writes_an_analysis_copy_whose_episodes_within_the_global_limit_carry_it(tmp_path: pathlib.Path) -> None:
    """A reused episode within the global limit is held to it in a new analysis copy (its limits the global ones, its
    source ``common``, an unrecorded reply cap the global one), and what it recorded goes to ``held_limits`` with the
    reason; an owed episode keeps what it recorded, the source database is untouched, and an existing copy is
    refused."""
    harness = results_db.Setup("harness20-qwen38-c", "c", "cpu", study="harness20", model="qwen38")
    db = tmp_path / "nov.db"
    seed(db, 0, "jacobi_2d", final=True, limits=LARGER, usage=(1_000_000, 3_600_000), setup=harness)
    seed(db, 1, "gemm", final=True, limits=LARGER, usage=(51_000_000, 3_600_000), setup=harness)
    before = db.read_bytes()
    into = tmp_path / "analysis.db"
    reasons = revision_reruns.hold(db, into)
    assert reasons == {"ran under a higher limit, its usage within the experiment's": 1}
    assert db.read_bytes() == before
    with contextlib.closing(sqlite3.connect(into)) as conn:
        rows = dict(
            conn.execute("SELECT kernel, token_limit || '/' || time_limit_s || '/' || limits_source FROM episodes")
        )
        (original,) = conn.execute("SELECT token_limit, time_limit_s, reason FROM held_limits").fetchall()
        (cap,) = conn.execute("SELECT reply_cap FROM episodes WHERE kernel = 'jacobi_2d'").fetchone()
    assert rows["jacobi_2d"] == f"{OWN[0]}/{OWN[1]}/common"
    assert rows["gemm"].startswith(f"{LARGER[0]}/{LARGER[1]}/")
    assert original[:2] == LARGER and original[2].startswith("ran under a higher limit")
    assert cap == 32768
    with pytest.raises(SystemExit, match="exists"):
        revision_reruns.hold(db, into)


def test_hold_truncates_an_episode_past_the_global_limit_where_that_limit_would_have_ended_it(
    tmp_path: pathlib.Path,
) -> None:
    """Rule C: an episode under a higher limit that went past the global one is cut where the global limit would have
    ended it. A caveman episode (multi, no recorded limits: 120M, 20 h from its launch env) past 16 h keeps its last
    submission before the 16 h deadline and loses the one after; a harness20 episode (120M recorded) past 50M consumed
    tokens never submitted before its first grade over 50M, so its best /score before it is promoted (best_scored),
    never the better one after it nor its /submit. Every grade from the cutoff is voided, the result is the limit's,
    the usage scaled to the cutoff, and the limits source ``truncated``."""
    caveman = results_db.Setup("llr40-qwen38-c-caveman", "c", "cpu", study="llr40", model="qwen38", packet="caveman")
    harness = results_db.Setup("harness20-qwen38-c", "c", "cpu", study="harness20", model="qwen38")
    db, hour, start = tmp_path / "nov.db", 3_600_000, 1_790_000_000_000
    timed = f"{caveman.setup}.n0.p0.w0"
    results_seed.submission(
        db, timed, "tsvc_2_s235", start + hour, setup=caveman, source="int a;", tokens_so_far=6_000_000
    )
    results_seed.score(db, timed, "tsvc_2_s235", start + 2 * hour, 4.0, setup=caveman, source="int b;")
    late = results_seed.submission(db, timed, "tsvc_2_s235", start + 17 * hour, speedup=9.0, setup=caveman, source="c")
    tokens = f"{harness.setup}.n0.p1.w1"
    for at, spent, speedup in ((1, 10, 1.5), (2, 30, 3.0), (3, 60, 9.0)):
        results_seed.score(
            db, tokens, "gemm", start + at * hour, speedup, setup=harness, source=f"int s{at};",
            tokens_so_far=spent * 1_000_000,
        )  # fmt: skip
    results_seed.submission(db, tokens, "gemm", start + 4 * hour, setup=harness, source="int d;", tokens_so_far=7)
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE episodes SET kernel = 'tsvc_2_s235', final_attempt_start_ms = ?, result = 'timeout', wall_ms = ?, "
            "fresh_input_tokens = ? WHERE label = ?",
            (start, 72_036_000, 30_000_000, timed),
        )
        conn.execute(
            "UPDATE episodes SET kernel = 'gemm', final_attempt_start_ms = ?, result = 'success', wall_ms = ?, "
            "fresh_input_tokens = ?, token_limit = ?, output_token_limit = 20000000, time_limit_s = ? WHERE label = ?",
            (start, 5 * hour, 80_000_000, *LARGER, tokens),
        )
        conn.commit()
    envs = tmp_path / "envs"
    envs.mkdir()
    (envs / f".env.{caveman.setup}").write_text("AGENT_MAX_TOKENS=120000000\nAGENT_TIMEOUT_SECONDS=72000\n")
    into = tmp_path / "analysis.db"
    reasons = revision_reruns.hold(db, into, [envs])
    assert reasons == {"truncated at the global time_limit_s": 1, "truncated at the global token_limit": 1}
    with contextlib.closing(sqlite3.connect(into)) as conn:
        episodes = {
            label: rest
            for label, *rest in conn.execute(
                "SELECT label, result, wall_ms, fresh_input_tokens, token_limit, time_limit_s, limits_source "
                "FROM episodes"
            )
        }
        voided = dict(conn.execute("SELECT id, reason LIKE 'budget: truncated%' FROM grades"))
        promoted = conn.execute("SELECT speedup, ts_ms FROM grades WHERE kind = 'promoted'").fetchall()
        reasons_held = [reason for (reason,) in conn.execute("SELECT reason FROM held_limits ORDER BY episode_id")]
    assert episodes[timed] == ["timeout", 57_600_000, 6_000_000, OWN[0], OWN[1], "truncated"]
    assert episodes[tokens] == ["budget", 3 * hour, 50_000_000, OWN[0], OWN[1], "truncated"]
    assert voided[late] == 1 and sum(voided.values()) == 3, voided
    assert promoted == [(3.0, start + 3 * hour)]
    assert "its last submission before the cutoff" in reasons_held[0] and "promoted" in reasons_held[1]
    slots, _ = revision_reruns.classify(into, SINCE_MS)
    assert {one.kernel: (one.klass, one.reason) for one in slots} == {
        "tsvc_2_s235": ("pending", ""),
        "gemm": ("pending", ""),
    }

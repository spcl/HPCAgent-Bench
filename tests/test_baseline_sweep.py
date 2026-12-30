# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench job baseline``: one compiler column over a tag, split over the tasks of a step."""

import contextlib
import dataclasses
import os
import pathlib
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import threading

import pytest

from hpcagent_bench.cluster import baseline, jobs, render_pool
from hpcagent_bench.cpf import canonical as cpf_canonical
from hpcagent_bench.harness import results_schema
from hpcagent_bench.support.collect import canon_db
from tests.conftest import RunFileWriter

#: A ``run-framework`` that records one canon row per call, as the real one does, and touches its shard DB.
WRITING_CLI = """
import os
import pathlib
import sys

from hpcagent_bench import config
from hpcagent_bench.support.collect import canon_db

if sys.argv[1] == "preflight":
    raise SystemExit(0)
args = sys.argv[2:]
value = lambda flag: args[args.index(flag) + 1]
row = {
    "run": value("--canon-run"), "column": value("-f"), "kernel": value("-b"), "preset": value("-p"),
    "datatype": "float64", "median_ms": 1.5, "validated": 1, "status": "ok", "failure": "",
    "build": config.current().record.build or None,
}
canon_db.record(pathlib.Path(value("--canon-db")), [row])
db = pathlib.Path(config.current().record.db_path)
if db.is_absolute():
    db.parent.mkdir(parents=True, exist_ok=True)
    db.touch()
"""

#: ``preflight --tools-only`` has to return, or the hang under test happens there, outside the per-kernel cap.
HANGING_CLI = (
    "import sys\nimport time\n\nif sys.argv[1:2] == ['preflight']:\n    raise SystemExit(0)\ntime.sleep(9999)\n"
)

#: A ``run-framework`` that dies by SIGKILL mid-sweep, as an outside killer (the OOM killer, the site) leaves one.
KILLED_CLI = (
    "import os, signal, sys\n\nif sys.argv[1:2] == ['preflight']:\n    raise SystemExit(0)\n"
    "os.kill(os.getpid(), signal.SIGKILL)\n"
)

#: A ``run-framework`` that fails for a reason other than a timeout or a signal.
EXITING_CLI = (
    "import sys\n\nif sys.argv[1:2] == ['preflight']:\n    raise SystemExit(0)\n"
    "print('a normal failure', file=sys.stderr)\nraise SystemExit(3)\n"
)

RLIMIT_CLI = (
    "import resource\n\n"
    "data_soft, data_hard = resource.getrlimit(resource.RLIMIT_DATA)\n"
    "as_soft, as_hard = resource.getrlimit(resource.RLIMIT_AS)\n"
    "print(f'RLIMIT_DATA={data_soft},{data_hard}')\n"
    "print(f'RLIMIT_AS={as_soft},{as_hard}')\n"
)


def stub_checkout(root: pathlib.Path, cli: str) -> pathlib.Path:
    """A checkout whose image interpreter answers ``-m hpcagent_bench.cli`` from ``cli``."""
    opt = root / "opt"
    opt.mkdir()
    (opt / "cli.py").write_text(cli)
    python = root / "image-python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        f'[[ "$1 $2" == "-m hpcagent_bench.cli" ]] && {{ shift 2; exec "{sys.executable}" "{opt / "cli.py"}" "$@"; }}\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    python.chmod(0o755)
    return opt


#: What the test's own job sets that a sweep step must not inherit: its cache roots, its DB and its Slurm task.
STEP_ONLY = frozenset(
    {
        "HPCAGENT_BENCH_CACHE",
        "HPCAGENT_BENCH_RUNS_ROOT",
        "HPCAGENT_BENCH_RESULTS_DIR",
        "HPCAGENT_BENCH_RECORD_DB_PATH",
        "HPCAGENT_BENCH_RECORD_BUILD",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_JOB_ID",
    }
)


def environment(root: pathlib.Path, **extra: str) -> dict[str, str]:
    """The step's environment: a private cache root, the stub interpreter."""
    env = {key: value for key, value in os.environ.items() if key not in STEP_ONLY}
    env.update(JIT_CACHE_ROOT=str(root / "jitcache"), HPCAGENT_BENCH_IMAGE_PYTHON=str(root / "image-python"))
    env.update(CANON_OPT_REPORTS="0", SLURM_CPUS_PER_TASK="2", **extra)
    return env


def sweep_of(
    root: pathlib.Path, opt: pathlib.Path, kernels: tuple[str, ...], managed: bool = True, **extra: str
) -> baseline.Sweep:
    """A sweep of column ``fakecol``; ``managed`` puts its out_root under the cache's runs root."""
    env = baseline.cache_environment(environment(root, **extra))
    out_root = (pathlib.Path(env["HPCAGENT_BENCH_RUNS_ROOT"]) / "canon" / "unit") if managed else root / "out"
    out_root.mkdir(parents=True)
    return baseline.Sweep("fakecol", out_root, kernels, "fuzzed", opt, env)


def canon_rows(sweep: baseline.Sweep) -> dict[str, dict]:
    return {str(row["kernel"]): row for row in canon_db.read(sweep.canon(), column=sweep.column)}


# the shared queue


def test_slots_claiming_one_queue_time_every_kernel_once(tmp_path: pathlib.Path) -> None:
    """The run phase has no fixed share: each slot times the next kernel no other slot of the job claimed, so a slow
    kernel holds one slot while the others keep taking work, and still no kernel is timed twice or left out."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("a", "b", "c"))
    claims = baseline.claims_dir(sweep, baseline.Phase.RUN)
    claims.mkdir(parents=True)
    assert render_pool.claim(claims, "b", "another-node:rank1")
    assert baseline.run(sweep, jobs.Rank(0, 2)) == 0
    assert baseline.run(sweep, jobs.Rank(1, 2)) == 0
    assert sorted(canon_rows(sweep)) == ["a", "c"]
    assert sorted(path.name for path in claims.iterdir()) == ["a", "b", "c"]


def test_begin_refuses_a_claims_directory_it_cannot_clear(tmp_path: pathlib.Path) -> None:
    """An uncleared claims dir makes every kernel look claimed by an earlier attempt: the phase would pass
    having timed nothing. A failed removal refuses the column with the path and the reason named."""
    sweep = sweep_of(tmp_path, stub_checkout(tmp_path, WRITING_CLI), ("a",))
    claims = baseline.claims_dir(sweep, baseline.Phase.RUN)
    claims.mkdir(parents=True)
    real_rmtree = shutil.rmtree

    def refuse(path: pathlib.Path, *args: object, **kwargs: object) -> None:
        if path == claims:
            raise OSError("read-only scratch")
        real_rmtree(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(baseline.shutil, "rmtree", refuse)
        with pytest.raises(SystemExit, match=r"could not clear .*\(read-only scratch\)"):
            baseline.begin(sweep)


def test_begin_drops_an_earlier_attempts_claims(tmp_path: pathlib.Path) -> None:
    """A rerun of the column in the same job must not read its kernels as taken."""
    sweep = sweep_of(tmp_path, stub_checkout(tmp_path, WRITING_CLI), ("a",))
    for phase in (baseline.Phase.RENDER, baseline.Phase.RUN):
        baseline.claims_dir(sweep, phase).mkdir(parents=True)
        assert render_pool.claim(baseline.claims_dir(sweep, phase), "a", "earlier")
    baseline.begin(sweep)
    assert not any(baseline.claims_dir(sweep, phase).exists() for phase in (baseline.Phase.RENDER, baseline.Phase.RUN))


def test_a_sweep_with_no_kernels_is_a_no_op_that_needs_no_dace_tree(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rank must neither crash nor need a working checkout or a results DB when there is nothing to time: a nonzero
    task exit makes ``srun`` tear down the sibling ranks that already have rows."""
    out_root = tmp_path / "out"
    out_root.mkdir()
    empty = tmp_path / "opt"
    empty.mkdir()
    sweep = baseline.Sweep("stubcol", out_root, (), "fuzzed", empty, {})
    assert baseline.run(sweep, jobs.Rank(3, 4)) == 0
    out = capsys.readouterr().out
    assert "no kernels" in out
    assert "0 rows" in out


# the per-kernel caps


def test_a_hung_kernel_is_killed_and_recorded_as_a_timeout_row_not_a_silent_gap(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled ``run-framework`` would hold a rank until the job's own limit killed it, and every kernel after it
    would get no row on any rank."""
    opt = stub_checkout(tmp_path, HANGING_CLI)
    sweep = sweep_of(tmp_path, opt, ("onlykernel",), managed=False, CANON_KERNEL_TIMEOUT_SEC="2")
    monkeypatch.setattr(baseline, "CHILD_TIMEOUT_HEADROOM_SECONDS", 1)  # the stub ignores --timeout
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    out = capsys.readouterr().out
    assert "FAILED onlykernel (wall timeout after 2s" in out
    row = canon_rows(sweep)["onlykernel"]
    assert (row["run"], row["status"], row["failure"]) == (sweep.run_label, "timeout", "timeout")
    # status != ok, so the row is tallied as crashed, and the nonzero-exit counter agrees with it.
    assert "1 rows -- 0 ok, 0 unsupported, 0 tool-missing, 1 crashed, 0 failed-in-column, 1 nonzero-exit" in out


def test_a_kernel_killed_by_a_signal_gets_a_crash_row_not_a_silent_gap(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Popen reports a signal death as a negative code: neither 0 nor the cap's 124."""
    opt = stub_checkout(tmp_path, KILLED_CLI)
    sweep = sweep_of(tmp_path, opt, ("onlykernel",), managed=False)
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    row = canon_rows(sweep)["onlykernel"]
    assert (row["status"], row["failure"], row["error"]) == ("crash", "crash", "killed by signal 9")
    assert "1 rows -- 0 ok, 0 unsupported, 0 tool-missing, 1 crashed, 0 failed-in-column, 1 nonzero-exit" in (
        capsys.readouterr().out
    )


def test_a_non_timeout_failure_gets_an_error_row(tmp_path: pathlib.Path) -> None:
    """A plain nonzero exit is as much a gap as a timeout: the kernel must be a row with its reason."""
    sweep = sweep_of(tmp_path, stub_checkout(tmp_path, EXITING_CLI), ("onlykernel",), managed=False)
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    row = canon_rows(sweep)["onlykernel"]
    assert (row["status"], row["failure"]) == ("crash", "error")
    assert "run-framework exited 3" in str(row["error"])


def test_a_missing_image_interpreter_refuses_instead_of_timing_a_host_python(tmp_path: pathlib.Path) -> None:
    """The launch hook names the image interpreter; falling back to the host's would time another Python."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("a",))
    sweep.environ.pop("HPCAGENT_BENCH_IMAGE_PYTHON")
    with pytest.raises(SystemExit, match="HPCAGENT_BENCH_IMAGE_PYTHON is unset"):
        baseline.run(sweep, jobs.Rank(0, 1))


@pytest.mark.parametrize(
    "knobs",
    [
        {"CANON_KERNEL_TIMEOUT_SEC": "120"},
        {"CANON_KERNEL_TIMEOUT_SEC": "0"},
        {"CANON_KERNEL_TIMEOUT_SEC": "7200s"},
        {"CANON_KERNEL_MEM_KB": "120 GiB"},
        {"CANON_KERNEL_MEM_KB": "0"},
    ],
)
def test_an_unusable_cap_is_refused_before_a_kernel_records_a_row(
    tmp_path: pathlib.Path, knobs: dict[str, str]
) -> None:
    """A wall cap at or under the child's headroom would hand it a non-positive ``--timeout``: a column of timeouts."""
    sweep = sweep_of(tmp_path, stub_checkout(tmp_path, WRITING_CLI), ("onlykernel",), managed=False, **knobs)
    with pytest.raises(SystemExit, match=next(iter(knobs))):
        baseline.run(sweep, jobs.Rank(0, 1))
    assert canon_rows(sweep) == {}


def rlimits_of(out: str) -> dict[str, tuple[int, int]]:
    """The stub's rlimits, from its LAST print of each name: the preflight gate prints them too, unconstrained."""
    limits = {}
    for name in ("RLIMIT_DATA", "RLIMIT_AS"):
        matches = re.findall(rf"^{name}=(-?\d+),(-?\d+)$", out, re.MULTILINE)
        assert matches, f"stub did not report {name}: {out!r}"
        limits[name] = (int(matches[-1][0]), int(matches[-1][1]))
    return limits


def test_the_default_cap_bounds_the_heap_not_the_address_space(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """RLIMIT_AS counts the ~97 GiB VRAM aperture hipInit reserves, so under it a GPU column crashed 7 of 40 kernels;
    RLIMIT_DATA does not count it and still rejects a real over-cap heap allocation."""
    opt = stub_checkout(tmp_path, RLIMIT_CLI)
    sweep = sweep_of(tmp_path, opt, ("onlykernel",), managed=False)
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    limits = rlimits_of(capfd.readouterr().out)
    heap = baseline.DEFAULT_KERNEL_MEM_KB * 1024  # CANON_KERNEL_MEM_KB unset: the default cap
    assert limits["RLIMIT_DATA"] == (heap, heap)
    assert limits["RLIMIT_AS"] == (resource.RLIM_INFINITY, resource.RLIM_INFINITY)


def test_canon_kernel_mem_kb_overrides_the_default(tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]) -> None:
    opt = stub_checkout(tmp_path, RLIMIT_CLI)
    sweep = sweep_of(tmp_path, opt, ("onlykernel",), managed=False, CANON_KERNEL_MEM_KB="2097152")
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    assert rlimits_of(capfd.readouterr().out)["RLIMIT_DATA"] == (2097152 * 1024, 2097152 * 1024)


#: A ``run-framework`` that reports the cores it may run on and the thread count it was handed.
PLACEMENT_CLI = (
    "import os\n\n"
    "print(f'AFFINITY={sorted(os.sched_getaffinity(0))}')\n"
    "print(f'OMP_NUM_THREADS={os.environ[\"OMP_NUM_THREADS\"]}')\n"
)


def test_a_slot_worker_times_each_kernel_pinned_to_its_numa_domain_with_one_thread_per_core(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A node-shape task forks one worker per NUMA domain and they time kernels at once: each kernel must get its
    slot's cores (the judge's grading_cpus), memory there, and that many threads -- not the task's whole cpuset."""
    from hpcagent_bench.harness import judge_scheduler, native_slot

    cores = sorted(native_slot.grading_cpus(None))
    if len(cores) < 4:
        pytest.skip("needs 4 physical cores to split into 4 domains")
    domains = [cores[i * len(cores) // 4 : (i + 1) * len(cores) // 4] for i in range(4)]
    for node, cpus in enumerate(domains):
        (tmp_path / "numa" / f"node{node}").mkdir(parents=True)
        (tmp_path / "numa" / f"node{node}" / "cpulist").write_text(",".join(map(str, cpus)) + "\n")
    monkeypatch.setattr(judge_scheduler, "NUMA_NODE_ROOT", tmp_path / "numa")
    monkeypatch.setattr(native_slot, "judge_slots", lambda: 4)
    opt = stub_checkout(tmp_path, PLACEMENT_CLI)
    sweep = sweep_of(tmp_path, opt, ("k0", "k1", "k2", "k3"), managed=False)  # rank 2 of 4, alone, claims them all
    native_slot.set_assigned_device(2)
    try:
        assert baseline.run(sweep, jobs.Rank(2, 4)) == 0
    finally:
        native_slot.set_assigned_device(None)
    out = capfd.readouterr().out
    assert re.findall(r"^AFFINITY=(.*)$", out, re.MULTILINE)[-1] == str(domains[2])
    assert re.findall(r"^OMP_NUM_THREADS=(\d+)$", out, re.MULTILINE)[-1] == str(len(domains[2]))


def test_each_rank_is_masked_to_one_hip_device_of_the_jobs_list() -> None:
    """``srun`` hands every task the job's whole gres and nothing downstream picks a device by rank."""
    env = {"ROCR_VISIBLE_DEVICES": "0,1,2,3"}
    assert [baseline.hip_device(env, rank) for rank in range(6)] == ["0", "1", "2", "3", "0", "1"]
    assert baseline.hip_device({}, 0) is None, "a CPU column inherits no list and keeps the step's binding"


def test_the_summary_counts_what_the_rows_say_not_the_exit_codes() -> None:
    """``run-framework`` exits 0 for a kernel a column merely does not support: ok needs status ok AND no failure."""
    rows: list[dict[str, object]] = [
        {"status": "ok", "failure": ""},
        {"status": "ok", "failure": "unsupported"},
        {"status": "ok", "failure": "tool_missing"},
        {"status": "crash", "failure": ""},
        {"status": "ok", "failure": "other"},
        {"status": "timeout", "failure": "timeout"},
    ]
    assert baseline.summary_line("c", 0, rows, 2) == (
        "canon c rank 0: 6 rows -- 1 ok, 1 unsupported, 1 tool-missing, 2 crashed, 1 failed-in-column, 2 nonzero-exit"
    )


# the managed work dir


def test_a_managed_work_dir_is_derived_from_the_cache_root_never_from_scratch(tmp_path: pathlib.Path) -> None:
    """``out_root`` under ``HPCAGENT_BENCH_RUNS_ROOT`` is what makes a sweep manage it at all, and that root comes
    from the cache roots' ``JIT_CACHE_ROOT``, not from a bare ``$SCRATCH/<name>`` spelled out here."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",))
    assert sweep.environ["HPCAGENT_BENCH_RUNS_ROOT"] == str(tmp_path / "jitcache" / "runs")
    assert sweep.managed
    assert not baseline.Sweep("c", tmp_path / "elsewhere", (), "S", opt, sweep.environ).managed


def test_a_managed_work_dir_survives_a_symlinked_scratch(tmp_path: pathlib.Path) -> None:
    """``run_action`` resolves the work dir; a runs root spelled through a symlink must still contain it."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    env = baseline.cache_environment(
        environment(tmp_path, JIT_CACHE_ROOT=str(link / "scratch" / ".hpcagentbench-cache" / "jit"))
    )
    out_root = pathlib.Path(env["HPCAGENT_BENCH_RUNS_ROOT"]) / "canon" / "unit"
    out_root.mkdir(parents=True)
    assert baseline.Sweep("fakecol", out_root.resolve(), ("fakekernel",), "fuzzed", opt, env).managed


def test_an_environment_that_names_no_cache_root_stops_the_sweep() -> None:
    with pytest.raises(SystemExit, match="baseline: set SCRATCH"):
        baseline.cache_environment({})


def test_the_per_rank_db_lands_under_the_work_dir_not_the_cwd(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run-framework``'s own default is repo-relative, so every rank's shard DB would land in the CWD of a job
    launched from the checkout."""
    monkeypatch.chdir(tmp_path)
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",))
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    assert (sweep.out_root / "db" / "fakecol" / "hpcagent_bench.db").is_file()
    assert not (tmp_path / "hpcagent_bench0.db").exists()


def test_an_unmanaged_out_root_keeps_its_default_db_and_is_never_finished(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Any directory outside the runs root accumulates: no DB redirection, its rows recorded, nothing deleted. The rows
    are not in that directory, so the job says where they are."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",), managed=False)
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    assert not (sweep.out_root / "db").exists()
    assert baseline.finish(sweep) == 0
    assert f"1 row(s) of run {sweep.run_label} in {sweep.canon()}" in capsys.readouterr().out
    assert (sweep.out_root / "dacecache-fakecol").is_dir()
    assert set(canon_rows(sweep)) == {"fakekernel"}


# Reproducer: Beverin job 827762 timed kernels for minutes into a canon.db of schema 48 and recorded none.
@pytest.mark.parametrize("managed", [True, False])
def test_a_results_database_of_another_schema_stops_the_sweep_at_its_start(
    tmp_path: pathlib.Path, managed: bool
) -> None:
    sweep = sweep_of(tmp_path, stub_checkout(tmp_path, WRITING_CLI), ("fakekernel",), managed=managed)
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    with contextlib.closing(sqlite3.connect(sweep.canon())) as conn:
        conn.execute("pragma user_version = 48")
        conn.commit()
    with pytest.raises(results_schema.SchemaVersionError, match="results migrate"):
        baseline.begin(sweep)


def test_finish_clears_the_build_tree_and_shard_db_and_keeps_the_rows(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The DaCe build tree and the shard DB are the disposable bulk; the canon row is the result."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",))
    baseline.run(sweep, jobs.Rank(0, 1))
    assert baseline.finish(sweep) == 0
    assert f"1 row(s) of run {sweep.run_label} in {sweep.canon()}" in capsys.readouterr().out
    assert not (sweep.out_root / "dacecache-fakecol").exists()
    assert not (sweep.out_root / "db" / "fakecol").exists()
    assert {name: row["validated"] for name, row in canon_rows(sweep).items()} == {"fakekernel": 1}


JIT_CACHE_CLI = (
    WRITING_CLI
    + """
for name in ("TRITON_CACHE_DIR", "NUMBA_CACHE_DIR"):
    pathlib.Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(os.environ[name]) / "entry").touch()
"""
)


def test_the_jit_caches_start_empty_in_the_sweep_and_go_with_its_build_tree(tmp_path: pathlib.Path) -> None:
    """Triton's and numba's caches live in the column's work dir: a cache kept across sweeps would make the timed
    build a cache load whose original cost neither tool records."""
    opt = stub_checkout(tmp_path, JIT_CACHE_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",))
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    caches = [baseline.jit_cache(sweep, tool) for tool in ("triton", "numba")]
    assert all((cache / "entry").is_file() and cache.parent == sweep.out_root for cache in caches)
    assert baseline.finish(sweep) == 0
    assert not any(cache.exists() for cache in caches)


def test_in_a_job_the_build_trees_are_node_local_and_the_rank_clears_them(tmp_path: pathlib.Path) -> None:
    """Inside a Slurm job no compile writes to the shared file system (job 762794): the trees go to $TMPDIR."""
    opt = stub_checkout(tmp_path, JIT_CACHE_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",), SLURM_JOB_ID="42", TMPDIR=str(tmp_path / "node"))
    local = baseline.build_root(sweep, jobs.Rank(0, 1))
    assert local.is_relative_to(tmp_path / "node" / "hpcagent-bench-42")
    env = baseline.rank_environment(sweep, jobs.Rank(0, 1), set())
    assert pathlib.Path(env["DACE_default_build_folder"]).parent == local
    assert pathlib.Path(env["TRITON_CACHE_DIR"]).parent == local
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    assert not local.exists()
    assert not (sweep.out_root / "dacecache-fakecol").exists()
    assert set(canon_rows(sweep)) == {"fakekernel"}


def test_a_column_that_recorded_no_row_still_finishes(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ())
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    assert baseline.finish(sweep) == 0
    assert "0 row(s)" in capsys.readouterr().out


def test_a_column_stamps_the_dace_commit_into_its_rows(tmp_path: pathlib.Path) -> None:
    """A canon row's ``build`` is the commit that keys the PCH cache, through the knob ``run-framework`` reads."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",))
    baseline.run(sweep, jobs.Rank(0, 1))
    assert canon_rows(sweep)["fakekernel"]["build"] == f"dace {cpf_canonical.dace_commit()[:9]}"


def test_a_caller_supplied_build_label_is_left_alone(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    run_config({"record.build": "extended-fork"})
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("fakekernel",))
    baseline.run(sweep, jobs.Rank(0, 1))
    assert canon_rows(sweep)["fakekernel"]["build"] == "extended-fork"


def test_a_dace_without_a_recorded_commit_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """``dace_commit`` raises for a dace whose install records no commit (a PyPI wheel, or none at all): the sweep's
    rank must exit naming the problem, not on a bare traceback from the CPF's lookup."""
    monkeypatch.setattr(
        baseline.cpf_canonical, "dace_commit", lambda: (_ for _ in ()).throw(RuntimeError("no commit recorded"))
    )
    with pytest.raises(SystemExit, match="dace's commit"):
        baseline.dace_sha()


def test_a_kernel_an_earlier_run_reached_never_resurrects(tmp_path: pathlib.Path) -> None:
    """A re-run into one work dir with a narrower tag must not keep the earlier run's row for a kernel it never
    reaches, and a kernel it does reach carries only this run's row: ``begin`` drops the earlier rows."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    sweep = sweep_of(tmp_path, opt, ("a", "b"))
    stale = {"run": sweep.run_label, "column": sweep.column, "preset": "fuzzed", "datatype": "float64", "status": "ok"}
    canon_db.record(sweep.canon(), [{**stale, "kernel": k, "median_ms": 999.0, "validated": 1} for k in "abz"])
    baseline.begin(sweep)
    for index in (1, 0):
        assert baseline.run(sweep, jobs.Rank(index, 2)) == 0
    rows = canon_rows(sweep)
    assert set(rows) == {"a", "b"}
    assert rows["a"]["median_ms"] == 1.5
    assert rows["b"]["median_ms"] == 1.5


# the tag and phases


def test_a_kernels_file_narrows_the_tag_and_is_read_sorted(tmp_path: pathlib.Path) -> None:
    """One name per line, comments and blanks dropped, replacing the tag's tag; the loop order must not depend on how
    the file was written."""
    names = tmp_path / "owed.txt"
    names.write_text("kmp\n# a comment line\ndfa  # rerun\n\n")
    assert baseline.resolve_kernels("fx40", "", names) == ("dfa", "kmp")


@pytest.mark.parametrize(
    ("names_text", "comma", "match"),
    [
        ("kmp\nnosuchkernel123\n", "", "nosuchkernel123"),
        (None, "", "missing or names no kernels"),
        ("# nothing\n", "", "missing or names no kernels"),
        (None, " , ", "names no kernel"),
    ],
    ids=["unknown_name", "missing_file", "blank_file", "empty_comma_list"],
)
def test_an_unknown_kernel_name_is_refused_not_silently_dropped(
    tmp_path: pathlib.Path, names_text: str | None, comma: str, match: str
) -> None:
    names = None if comma else tmp_path / "owed.txt"
    if names is not None and names_text is not None:
        names.write_text(names_text)
    with pytest.raises(SystemExit, match=match):
        baseline.resolve_kernels("", comma, names)


def test_a_comma_list_strips_its_names() -> None:
    assert baseline.resolve_kernels("", " dfa , kmp ", None) == ("dfa", "kmp")


def test_the_whole_tag_is_the_tag_when_nothing_narrows_it() -> None:
    assert len(baseline.resolve_kernels("fx40", "", None)) == 9


def test_a_column_alias_sweeps_under_the_spelling_its_rows_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--column c`` builds the sweep with the alias's column, so every phase of the job sees one key."""
    import argparse

    seen: list[baseline.Sweep] = []
    monkeypatch.setattr(baseline, "cache_environment", lambda environ: {"JIT_CACHE_ROOT": str(tmp_path)})
    monkeypatch.setattr(baseline, "begin", seen.append)
    args = argparse.Namespace(
        column="c",
        out_root=tmp_path / "out",
        tag="",
        kernels="gemm",
        kernels_file=None,
        preset="S",
        datatype="",
        phase="begin",
        opt=None,
    )
    assert baseline.run_action(args, jobs.Rank(0, 1)) == 0
    assert seen[0].column == "cc"
    from hpcagent_bench.columns import FRAMEWORKS

    assert FRAMEWORKS.canonical("c") == "cc"
    baseline.check_column("c")  # an alias is a known column: the sweep can run it
    with pytest.raises(SystemExit, match="unknown column"):
        baseline.check_column("nosuchcolumn")


def test_one_phase_of_a_multi_task_step_must_be_named(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``all`` runs begin, run and finish in one task; with several there is no barrier between them."""
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("SLURM_PROCID", "1")
    code = subprocess.run(
        [sys.executable, "-m", "hpcagent_bench", "job", "baseline", "--column", "numba", "--out-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "SLURM_NTASKS": "4", "SLURM_PROCID": "1"},
    )
    assert code.returncode != 0, code.stderr
    assert "run --phase begin" in code.stderr, code.stderr


def test_a_device_column_with_no_gpu_behind_it_says_so(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A device column on a step with no GPU says so instead of reporting a decline for every kernel."""
    opt = stub_checkout(tmp_path, WRITING_CLI)
    plain = sweep_of(tmp_path, opt, ("fakekernel",), managed=False)
    no_gpu = {k: v for k, v in plain.environ.items() if not k.endswith("_VISIBLE_DEVICES")}
    sweep = dataclasses.replace(plain, environ=no_gpu)
    device = dataclasses.replace(sweep, column="ppcg_hip")
    assert baseline.run(device, jobs.Rank(0, 1)) == 0
    assert "ppcg_hip builds for a device but the step holds no GPU" in capsys.readouterr().err
    assert baseline.run(sweep, jobs.Rank(0, 1)) == 0
    assert "holds no GPU" not in capsys.readouterr().err, "a CPU column is not told to hold GPUs"


def test_canon_db_writes_wait_for_the_cross_node_lock_and_use_a_rollback_journal(tmp_path: pathlib.Path) -> None:
    """Ranks on several nodes share ``canon.db``. WAL keeps its locks in one host's shared memory, so the file uses a
    rollback journal, and a write waits for the ``<db>.lock`` another process holds."""
    db = tmp_path / "canon.db"
    with subprocess.Popen(
        [sys.executable, "-c", (
            "import fcntl, sys\n"
            f"lock = open({str(db) + '.lock'!r}, 'a')\n"
            "fcntl.lockf(lock, fcntl.LOCK_EX)\n"
            "print('held', flush=True)\n"
            "sys.stdin.readline()\n"
        )],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as holder:  # fmt: skip
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "held"
        row = {"run": "r", "column": "numba", "kernel": "k", "preset": "S", "datatype": "float64", "status": "ok"}
        writer = threading.Thread(target=canon_db.record, args=(db, [row]))
        writer.start()
        writer.join(timeout=1.0)
        assert writer.is_alive(), "a write went ahead while another process held the canon lock"
        holder.stdin.write("\n")
        holder.stdin.flush()
        assert holder.wait(timeout=30) == 0
        writer.join(timeout=60)
        assert not writer.is_alive()
    assert [r["kernel"] for r in canon_db.read(db, run="r")] == ["k"]
    with contextlib.closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"

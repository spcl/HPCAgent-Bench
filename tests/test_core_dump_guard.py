# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Nothing this repo runs may leave core dumps in the checkout. Beverin's ``core_pattern`` is the machine-global
``core_%h_%p``, so a crashing process writes a multi-GB dump into its CWD -- the checkout."""

import os
import pathlib
import subprocess
import sys

import pytest

from hpcagent_bench import core_dumps, paths
from tests.fresh_module import module_at

check_core_dumps = module_at(paths.ROOT / "helpers" / "scripts" / "checks" / "check_core_dumps.py")

CHECKER = paths.ROOT / "helpers" / "scripts" / "checks" / "check_core_dumps.py"


def checker_rc(target: pathlib.Path) -> int:
    """The check's verdict on one file, through the SCRIPT -- main() owns the offender rule."""
    done = subprocess.run([sys.executable, str(CHECKER), str(target)], capture_output=True, text=True, check=False)
    return done.returncode


def test_every_tracked_shell_script_disables_core_dumps() -> None:
    """Every .sbatch, .sh and shell shebang: wrappers, login-node helpers and the agent's own tool."""
    missing = [p for p in check_core_dumps.shell_scripts([]) if not check_core_dumps.guarded(p.read_text())]
    assert not missing, f"shell scripts without `{check_core_dumps.GUARD}`: {[str(p) for p in missing]}"


def test_every_sbatch_emitter_disables_core_dumps() -> None:
    """A .py/.sh that writes an SBATCH header submits a job too, and the suffix check misses it."""
    missing = [p for p in check_core_dumps.emitters([]) if not check_core_dumps.guarded(p.read_text())]
    assert not missing, f"sbatch emitters without `{check_core_dumps.GUARD}`: {[str(p) for p in missing]}"


def test_an_emitter_scan_keeps_the_script_scope_for_staged_paths(tmp_path: pathlib.Path) -> None:
    """The core-dumps hook filters no paths itself, so a doc that QUOTES a job header reaches the check with the
    staged set: the emitter scan keeps the .py/.sh scope of the whole-tree run."""
    doc = tmp_path / "submit.md"
    doc.write_text("# How to submit\n\n    #SBATCH --job-name=demo\n    srun ./kernel\n")
    assert check_core_dumps.emitters([str(doc)]) == []
    assert checker_rc(doc) == 0, "a doc quoting a header is not an emitter and must not block a commit"
    emitter = tmp_path / "emit.py"
    emitter.write_text('HEADER = """#!/bin/bash\\n#SBATCH --job-name=x\\n"""\n')
    assert check_core_dumps.emitters([str(emitter)]) == [emitter], "a real .py emitter is still named"


def test_unguarded_shell_script_is_reported(tmp_path: pathlib.Path) -> None:
    """A deliberately unguarded .sh fails the check, and the same file passes once guarded. The repo being clean
    proves only that nothing is wrong today, not that the check looks -- and the scope it looks at is exactly what
    was widened."""
    bad = tmp_path / "launcher.sh"
    bad.write_text("#!/usr/bin/env bash\nset -euo pipefail\nsrun ./kernel\n")
    assert checker_rc(bad) == 1, "an unguarded .sh must fail the check"

    good = tmp_path / "guarded.sh"
    good.write_text("#!/usr/bin/env bash\nset -euo pipefail\nulimit -c 0\nsrun ./kernel\n")
    assert checker_rc(good) == 0

    # No suffix at all: hpcagent-bench-tool is a `#!/bin/sh` one-liner, and the suffix rule that replaced the .sbatch
    # rule still walked straight past it.
    extensionless = tmp_path / "agent-tool"
    extensionless.write_text('#!/bin/sh\nexec python3 "$0.py" "$@"\n')
    assert checker_rc(extensionless) == 1, "a shell shebang is an entry point whatever it is called"


def test_a_non_utf8_script_is_reported_not_crashed_on(tmp_path: pathlib.Path) -> None:
    """A latin-1 comment byte must not traceback the checker (the hook then dies with no verdict): the unguarded
    script is still named, and --fix leaves the byte it only meant to read in place."""
    bad = tmp_path / "latin1.sh"
    bad.write_bytes(b"#!/usr/bin/env bash\n# Fr\xe9d\xe9ric's launcher, 5 \xb5s per step\nsrun ./kernel\n")
    assert checker_rc(bad) == 1
    subprocess.run([sys.executable, str(CHECKER), "--fix", str(bad)], capture_output=True, text=True, check=False)
    assert b"Fr\xe9d\xe9ric" in bad.read_bytes(), "--fix rewrote bytes outside the guard it inserted"
    assert "ulimit -c 0" in bad.read_text(encoding="utf-8", errors="surrogateescape")


def test_script_that_re_enables_core_dumps_is_reported(tmp_path: pathlib.Path) -> None:
    """The guard STRING is not proof: a later `ulimit -c unlimited` turns dumps back on."""
    header = "#!/bin/bash\n#SBATCH --job-name=x\nulimit -c 0\n"
    rearmed = tmp_path / "rearmed.sbatch"
    rearmed.write_text(header + "srun bash -c 'ulimit -c unlimited; ./kernel'\n")
    assert checker_rc(rearmed) == 1, "a re-enabling script must fail even with the guard present"

    marked = tmp_path / "marked.sbatch"
    marked.write_text(header + "srun bash -c '\n  ulimit -c unlimited  # core-dumps-ok: gdb reads it\n  ./kernel\n'\n")
    assert checker_rc(marked) == 0, "a re-enable that says why passes"


def test_fix_does_not_splice_into_a_quoted_inner_shell(tmp_path: pathlib.Path) -> None:
    """--fix inserts after the header, not at the LAST `set -` line -- which sat inside a string."""
    target = tmp_path / "inner.sbatch"
    target.write_text("#!/bin/bash\n#SBATCH --job-name=x\nset -uo pipefail\nsrun bash -c '\n  set -x\n  ./kernel\n'\n")
    subprocess.run([sys.executable, str(CHECKER), "--fix", str(target)], capture_output=True, text=True, check=False)
    lines = target.read_text().splitlines()
    assert lines[lines.index("ulimit -c 0") - 1].startswith("#"), "guard landed outside the leading block"
    assert lines.index("ulimit -c 0") < lines.index("srun bash -c '"), "guard must precede the work"
    assert checker_rc(target) == 0


def test_nothing_samples_stacks_with_the_faulthandler_watchdog() -> None:
    """``faulthandler.dump_traceback_later`` is the one API that reliably CAUSES the core dump. Its watchdog is a C
    thread that walks every other thread's ``_PyInterpreterFrame`` chain with no GIL and no synchronisation."""
    needle = "dump_traceback_later"
    here = pathlib.Path(__file__).resolve()
    hits = [
        path
        for path in check_core_dumps.tracked(paths.ROOT, "*.py")
        if path.resolve() != here and needle in path.read_text(encoding="utf-8", errors="ignore")
    ]
    assert not hits, f"{needle} samples frames without the GIL and segfaults: {[str(p) for p in hits]}"


def core_limit_after_import(extra: dict[str, str]) -> tuple[int, int]:
    """(soft, hard) RLIMIT_CORE in a child that raised soft to hard and THEN imported the package."""
    probe = (
        "import resource\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_CORE)\n"
        "resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))\n"
        "import hpcagent_bench\n"
        "print(*resource.getrlimit(resource.RLIMIT_CORE))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=dict(os.environ, **extra), check=True
    )
    soft, hard = (int(field) for field in done.stdout.split())
    return soft, hard


@pytest.mark.parametrize("opt_out", [False, True], ids=["floor", "opt-out"])
def test_importing_the_package_drops_the_core_limit(opt_out: bool) -> None:
    """The python-side half: a python process started outside the repo still cannot write a core. A debugger session
    that asks for the dump gets it -- the guard is a floor, not a wall."""
    soft, hard = core_limit_after_import({core_dumps.ALLOW: "1"} if opt_out else {})
    if opt_out:
        assert soft == hard, f"{core_dumps.ALLOW}=1 must leave the caller's limit alone"
    else:
        assert soft == 0, "import hpcagent_bench must drop RLIMIT_CORE even from a shell that raised it"


JUDGE_PROBE = """
import resource, subprocess, sys
from hpcagent_bench import config
from hpcagent_bench.harness import service_server
with config.overridden("judge.core_dumps", sys.argv[1] == "true"):
    service_server.enable_crash_traces()
child = "import hpcagent_bench, resource; print(resource.getrlimit(resource.RLIMIT_CORE)[0])"
grading_child = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, check=True)
soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
print(soft, hard, grading_child.stdout.strip())
"""


def judge_core_limits(core_dumps_key: str) -> tuple[int, int, int]:
    """(judge soft, judge hard, grading child soft) for a judge that imported the package (soft 0) and started under
    ``judge.core_dumps``, with one child started the way it starts a grading child."""
    done = subprocess.run(
        [sys.executable, "-c", JUDGE_PROBE, core_dumps_key], capture_output=True, text=True, check=True
    )
    soft, hard, child = (int(field) for field in done.stdout.split())
    return soft, hard, child


def test_the_judge_keeps_its_own_core_only_when_the_setup_asks() -> None:
    """A crash-diagnosis setup wants the judge's core; every other setup keeps the floor."""
    soft, hard = judge_core_limits("true")[:2]
    assert hard != 0, "precondition: this shell's hard limit forbids any core, nothing to test"
    assert soft == hard
    assert judge_core_limits("false")[0] == 0


def test_a_grading_child_of_a_core_keeping_judge_still_dumps_nothing() -> None:
    """The judge's children run submissions, which crash by the dozen: they re-import the package and drop back to 0
    although they inherit the judge's raised limit."""
    assert judge_core_limits("true")[2] == 0


def test_the_sourced_floor_leaves_the_hard_limit_for_a_judge_core_setup() -> None:
    """``ulimit -c 0`` sets BOTH limits, after which nothing below can raise its own. site_dir.sh used to do that
    after site_env.sh's soft floor, so a judge-core setup lost its dump. Sourcing site_env.sh must floor only soft."""
    probe = (
        "ulimit -H -c 1024\n"
        f". {paths.ROOT}/helpers/scripts/site_env.sh\n"
        'printf "%s %s\\n" "$(ulimit -H -c)" "$(ulimit -S -c)"'
    )
    done = subprocess.run(
        ["bash", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.split() == ["1024", "0"], done.stdout


def test_a_launcher_that_sources_the_one_floor_is_guarded(tmp_path: pathlib.Path) -> None:
    """The checker accepts the sourced floor, so launchers need no second `ulimit -c` of their own."""
    launcher = tmp_path / "launcher.sh"
    launcher.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n. {paths.ROOT}/helpers/scripts/site_dir.sh\n")
    assert checker_rc(launcher) == 0


#: Sourced helpers on the judge's launch path: a bare `ulimit -c 0` in one of them destroys the hard limit.
SOURCED_FLOORED = (
    "hpcagent_bench/cluster/job_step.sh",
    "hpcagent_bench/cluster/prepare_job.sh",
    "hpcagent_bench/cluster/job_guard.sh",
    "hpcagent_bench/cluster/pin_env_kv.sh",
    "hpcagent_bench/cluster/record_identity.sh",
    "hpcagent_bench/cluster/node_monitor.sh",
    "hpcagent_bench/cluster/jit_cache_layer.sh",
)


@pytest.mark.parametrize("script", SOURCED_FLOORED)
def test_a_sourced_cluster_helper_floors_only_the_soft_core_limit(script: str, tmp_path: pathlib.Path) -> None:
    """Sourcing a helper's leading region (job_step.sh's included) leaves ``ulimit -H -c`` intact, so a judge-core
    setup can still raise its own soft limit; the soft floor still reads 0."""
    lines = (paths.ROOT / script).read_text().splitlines()
    guard = next(i for i, line in enumerate(lines) if line.startswith("ulimit ") and "-c 0" in line)
    region = tmp_path / "region.sh"
    region.write_text("\n".join(lines[: guard + 1]) + "\n")
    done = subprocess.run(
        [
            "bash",
            "-c",
            'ulimit -H -c 1024; . "$1"; printf "%s %s\\n" "$(ulimit -H -c)" "$(ulimit -S -c)"',
            "bash",
            str(region),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.split() == ["1024", "0"], done.stderr

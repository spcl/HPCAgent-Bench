# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The helper job scripts start the steps their shell bodies and job_step.sh started
(tests/data/launch_parity/helper.json was recorded from those)."""

import json
import pathlib
import subprocess
import sys

import pytest

from hpcagent_bench import paths
from tests.bash_stub import bash_stub
from tests.conftest import write_run_file
from tests.test_job_step import JUDGE_EDF, LSCPU

GOLDEN = pathlib.Path(__file__).parent / "data" / "launch_parity" / "helper.json"
CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))
#: What the shell's gang step left to Slurm's defaults, and what every step now states.
STATED = {"--export=ALL"}
GANG_STATED = STATED | {"--kill-on-bad-exit=0", "--mem-bind=local", "--oom-kill-step=0"}


def started(argv: list[str]) -> dict[str, object]:
    """One srun argv as its options, the values handed to the task by name, and the verb the task runs."""
    command = argv.index("env")
    verb = argv.index("--")
    pairs = [word.split("=", 1) for word in argv[command + 1 : verb] if "=" in word and " " not in word]
    return {"options": sorted(argv[:command]), "handed": dict(pairs), "verb": argv[verb + 1 :]}


@pytest.mark.parametrize("name", CASES)
def test_a_helper_job_starts_the_steps_the_shell_started(tmp_path: pathlib.Path, name: str) -> None:
    case = CASES[name]
    bash_stub(
        tmp_path / "bin",
        "srun",
        f'[[ "$1" == --help ]] && {{ echo --oom-kill-step; exit 0; }}\n'
        f'f=$(mktemp {tmp_path}/step.XXXXXX); printf "%s\\0" "$@" >"$f"',
    )
    bash_stub(tmp_path / "bin", "scontrol", f"printf 'n%s\\n' {'1 2 3 4' if name == 'gangs' else '1 2'}")
    bash_stub(tmp_path / "bin", "lscpu", f"cat <<'EOF'\n{LSCPU}\nEOF")
    (tmp_path / "judge.toml").write_text(f'image = "{tmp_path}/x.sqsh"\n{JUDGE_EDF}')
    (tmp_path / "x.sqsh.sha256").write_text("ab12  x\n")
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "SCRATCH": str(tmp_path / "scratch"),
        "HPCAGENT_BENCH_SCRATCH": str(tmp_path / "hbscratch"),
        "HPCAGENT_BENCH_REPO": str(paths.ROOT),
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
        "HPCAGENT_BENCH_RUN": str(write_run_file(case["config"])),
        "SLURM_JOB_ID": "1",
        "SLURM_JOB_NODELIST": "n[1-2]",
        "SLURM_NTASKS": "4",
        "SLURM_CPUS_PER_TASK": "2",
        **{key: value.replace("{ROOT}", str(tmp_path)) for key, value in case["env"].items()},
    }
    script = paths.ROOT / "hpcagent_bench" / "cluster" / f"{case['script']}.sbatch"

    host = [] if "JUDGE_EDF" in env else ["--host"]
    done = subprocess.run(
        ["bash", str(script), *host, *case["args"]], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )

    assert done.returncode == 0, done.stderr
    logs = [path.read_text() for path in tmp_path.glob("step.*")]
    plain = [text.replace(str(tmp_path), "{ROOT}").replace(str(paths.ROOT), "{REPO}") for text in logs]
    steps = sorted((started(text.split("\0")[:-1]) for text in plain), key=lambda step: str(step["verb"]))
    want = sorted(case["steps"], key=lambda step: str(step["verb"]))
    for step, shell in zip(steps, want, strict=True):
        added = GANG_STATED if name == "gangs" else STATED
        assert set(step["options"]) == set(shell["options"]) | added
        assert shell["handed"].items() <= step["handed"].items()
        assert sorted(step["verb"]) == sorted(shell["verb"])

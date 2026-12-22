# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``containers/images/site_compilers.sbatch`` grades one CPF form per ``build.compiler.c`` family."""

import os
import pathlib
import subprocess
import sys

from hpcagent_bench import config, paths

SBATCH = paths.ROOT / "containers" / "images" / "site_compilers.sbatch"


def test_each_cpf_grade_of_the_site_compiler_job_runs_with_its_compiler_family(tmp_path: pathlib.Path) -> None:
    """# Reproducer: the job picked the family through an env variable nothing reads, so every family was graded with
    the default compiler."""
    script = SBATCH.read_text(encoding="utf-8")
    start = script.index("for family in gcc llvm")
    loop = script[start : script.index('exit "${status}"', start)]
    (tmp_path / "cpf.py").write_text(
        "from hpcagent_bench import config\nprint(config.get('build.compiler.c'))\n", encoding="utf-8"
    )
    # in_image runs the step here, without a container, and no site compiler is installed.
    program = f'set -euo pipefail\nin_image() {{ "$@"; }}\nhas() {{ false; }}\nstatus=0\n{loop}exit "$status"\n'
    env = {
        **os.environ,
        "HPCAGENT_BENCH_IMAGE_PYTHON": sys.executable,
        config.env_name("cpf.cache"): str(tmp_path / "cpf"),
        "SCRATCH": str(tmp_path),
        "work": str(tmp_path),
    }
    done = subprocess.run(["bash", "-c", program], capture_output=True, text=True, check=True, env=env)
    assert done.stdout.split() == ["gcc", "llvm"]

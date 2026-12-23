# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The launcher's typed files, the step plan the engine image loads by path, and the ``plan`` CLI."""

import ast
import importlib.util
import json
import pathlib
import sys

import pydantic
import pytest

from hpcagent_bench import paths
from hpcagent_bench.launch import __main__ as launch_cli
from hpcagent_bench.launch import model, plan_schema

PLAN_SCHEMA = paths.ROOT / "hpcagent_bench" / "launch" / "plan_schema.py"

SPEC = {
    "setup": "tuner-c",
    "experiment": "smoke",
    "stamp": "20261221",
    "run_file": "/runs/smoke/run.yaml",
    "problems_file": "/runs/smoke/problems.txt",
    "setups_file": None,
    "run_root": "/scratch/runs",
    "kernels": ["gemm", "jacobi_2d"],
    "tuner": "autotune",
    "inference_nodes": 0,
    "agent_nodes": 1,
    "judge_nodes": 1,
    "walltime_s": 14400,
    "code_tree": None,
    "record_commit": "228d45e4c9",
}


def test_job_spec_round_trips_and_refuses_an_unknown_key(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(SPEC))
    spec = model.load_job_spec(path)
    assert spec.run_root == pathlib.Path("/scratch/runs")
    assert model.JobSpec.model_validate_json(spec.model_dump_json()) == spec
    with pytest.raises(pydantic.ValidationError, match="PROBLEMS_FILE"):
        model.JobSpec.model_validate_json(json.dumps({**SPEC, "PROBLEMS_FILE": "/x"}))
    with pytest.raises(pydantic.ValidationError, match="walltime_s"):
        model.JobSpec.model_validate_json(json.dumps({**SPEC, "walltime_s": 0}))


def test_fused_config_takes_whole_or_fractional_poll_seconds(tmp_path: pathlib.Path) -> None:
    base = {"min_left_seconds": 3600, "release_grace_seconds": 0, "reassign": False, "inbox": None, "note_file": "note"}
    path = tmp_path / "fused.json"
    for poll in (30, 0.1):
        path.write_text(json.dumps({**base, "poll_seconds": poll}))
        assert model.load_fused_config(path).poll_seconds == poll
    with pytest.raises(pydantic.ValidationError, match="reassign"):
        model.FusedConfig.model_validate_json(json.dumps({**base, "poll_seconds": 1, "reassign": "0"}))


def test_plan_schema_imports_only_pydantic_and_the_standard_library() -> None:
    tree = ast.parse(PLAN_SCHEMA.read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import cannot load by path"
            roots.add(str(node.module).split(".")[0])
    assert roots - set(sys.stdlib_module_names) == {"pydantic"}


def test_plan_schema_loads_by_path_and_names_a_missing_rank(tmp_path: pathlib.Path) -> None:
    """As the engine image loads it: no package, the file alone."""
    spec = importlib.util.spec_from_file_location("plan_schema_by_path", PLAN_SCHEMA)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "inference.json"
    written = plan_schema.StepPlan(
        role="inference",
        run_id="77",
        ranks=(
            plan_schema.RankCommand(
                rank=0, argv=("-m", "vllm"), env={"NCCL_DEBUG": "WARN"}, health_url="http://n0/health"
            ),
        ),
        monitor_dir=tmp_path,
        monitor_interval_s=5,
        smi_timeout_s=30,
        log_dir=tmp_path,
        hf_home=tmp_path,
        cache_roots={"TRITON_CACHE_DIR": tmp_path},
        aiter_root=tmp_path,
        aiter_fallback="vllm",
        moe_configs=tmp_path,
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="",
        temperature=None,
        jit_layer=None,
    )
    path.write_text(written.model_dump_json())
    plan = module.load(path)
    assert plan.command(0).env == {"NCCL_DEBUG": "WARN"}
    with pytest.raises(ValueError, match="no rank 1"):
        plan.command(1)


def test_plan_cli_prints_the_plan(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(SPEC))
    assert launch_cli.main(["plan", str(path), "--nodelist", "n1,n2", "--json"]) == 0
    plan = model.Plan.model_validate_json(capsys.readouterr().out)
    assert plan.nodes == ("n1", "n2")
    assert plan.job.setup == "tuner-c"
    with pytest.raises(SystemExit):
        launch_cli.main(["plan", str(path), "--nodelist", "n[1-2]"])
    assert "flat comma list" in capsys.readouterr().err

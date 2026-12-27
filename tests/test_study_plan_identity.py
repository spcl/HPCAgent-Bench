# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A study's plan is generated from the setups a dry run stages, and every submit and every job is held to it: the
resolved settings of its setup and the fingerprints of its tasks."""

import json
import os
import pathlib

import pytest

from hpcagent_bench import config, problem_file, run_file
from hpcagent_bench.cluster import env_spec, experiment
from hpcagent_bench.launch import prepare
from hpcagent_bench.results import assignments, owed_classes, setup_identity
from hpcagent_bench.results.assignments import AssignmentPlan, PlanError
from tests import test_submit as submitter
from tests.study_plans import arm, task

TASKS = ("gemm", "atax")


def plan(**over: object) -> AssignmentPlan:
    return AssignmentPlan.model_validate(
        {
            "study_revision": "r1",
            "panel": "pilot",
            "budget_id": "cap",
            "frozen_ms": 1,
            "repeats": 2,
            "policies": ["delivery"],
            "conditions": [arm("on", "s-on"), arm("off", "s-off")],
            "tasks": [task(name) for name in TASKS],
        }
        | over
    )


def line(kernel: str, slot: int) -> problem_file.ProblemLine:
    return problem_file.ProblemLine.model_construct(id=0, kernel=kernel, task="t", slot=slot)


WAVE = [line(kernel, slot) for kernel in TASKS for slot in (1, 2)]


def settings(condition: str, **over: object) -> dict[str, str]:
    return (
        AssignmentPlan.model_validate(plan().model_dump() | {"conditions": [arm(condition, "x", **over)]})
        .conditions[0]
        .settings
    )


def test_a_job_and_a_rerun_of_one_search_run_as_planned() -> None:
    assignments.check_job(plan(), "s-on", settings("on"), WAVE)
    assignments.check_job(plan(), "s-off", settings("off"), WAVE[:1])


@pytest.mark.parametrize(
    ("setup", "found", "run", "why"),
    [
        ("s-on", settings("off"), WAVE, 'agent.submission_mode: planned "icml-preview-on", found "icml-preview-off"'),
        ("s-on", settings("on", agent__timeout_s=7200), WAVE, "agent.timeout_s: planned nothing, found 7200"),
        ("s-on", settings("on", inference__model_revision="b" * 40), WAVE, "inference.model_revision"),
        ("s-on", settings("on", agent__harness_version="2.0.1"), WAVE, "agent.harness_version"),
        ("s-new", settings("on"), WAVE, "setup 's-new' is no condition of the plan"),
        ("s-on", settings("on"), [line("bicg", 1)], "task 'bicg' is in the run"),
        ("s-on", settings("on"), [line("gemm", 3)], "repeat 3 of 2 planned"),
    ],
    ids=["swapped-policy", "longer-limit", "weights", "harness-version", "setup", "kernel", "repeat"],
)
def test_a_job_that_is_not_what_was_planned_is_refused(
    setup: str, found: dict[str, str], run: list[problem_file.ProblemLine], why: str
) -> None:
    with pytest.raises(PlanError) as refused:
        assignments.check_job(plan(), setup, found, run)
    assert why in str(refused.value)


@pytest.mark.parametrize(
    ("limit", "final", "why"),
    [
        (7200, 7200, ""),
        (5400, 7200, ""),
        (7201, 7200, "agent.timeout_s: planned 3600, found 7201"),
        (1800, 7200, "agent.timeout_s: planned 3600, found 1800"),
        (7200, None, "agent.timeout_s: planned 3600, found 7200"),
    ],
)
def test_an_extension_runs_up_to_the_plans_final_time_limit(limit: int, final: int | None, why: str) -> None:
    arms = [arm("on", "s-on", agent__timeout_s=3600, record__limits_source="common")]
    planned = plan(conditions=arms, final_time_limit_s=final)
    found = settings("on", agent__timeout_s=limit, record__limits_source="extended")
    if why:
        with pytest.raises(PlanError) as refused:
            assignments.check_job(planned, "s-on", found, WAVE)
        assert why in str(refused.value)
    else:
        assignments.check_job(planned, "s-on", found, WAVE)
    with pytest.raises(PlanError, match="agent.harness_version"):
        assignments.check_job(planned, "s-on", found | {"agent.harness_version": '"2.0.1"'}, WAVE)


@pytest.mark.parametrize("first", [7200, None])
def test_a_final_time_limit_below_a_first_one_is_refused(first: int | None) -> None:
    with pytest.raises(ValueError, match="final_time_limit_s 3600"):
        plan(conditions=[arm("on", "s-on", agent__timeout_s=first)], final_time_limit_s=3600)


@pytest.mark.parametrize("field", ["task_hash", "sizes_hash"])
def test_a_task_whose_definition_or_sizes_moved_is_refused_naming_the_field(field: str) -> None:
    """# Reproducer: conditional reduction went from 180M to 18M elements at M without moving its task fingerprint."""
    stale = plan(tasks=[task("gemm") | {field: "0" * 64}, task("atax")])
    with pytest.raises(PlanError, match=f"task 'gemm': {field} planned 0000"):
        assignments.check_job(stale, "s-on", settings("on"), WAVE)
    with pytest.raises(PlanError, match=f"task 'gemm': {field} planned 0000"):
        assignments.check_against_run(stale, launch(), TASKS)


def launch(**run: object) -> run_file.Experiment:
    """A run file of the plan's setups."""
    keys = {
        "base": "experiment",
        "kernels": {"file": "k.txt"},
        "models": ["qwen38"],
        "languages": ["c"],
        "packets": ["icml-preview-on", "icml-preview-off"],
        "repeat": 2,
    }
    return run_file.Experiment.model_validate({"run": keys | run})


def test_a_submit_is_held_to_the_exact_setups_not_to_their_number() -> None:
    """Two arms of one policy, or another language, keep every count."""
    named = [arm(name, f"s-{name}", model="qwen38") for name in ("on", "off")]
    assignments.check_against_run(plan(conditions=named), launch(), TASKS)
    twice = [named[0], arm("on", "s-on-2", model="qwen38") | {"condition": "off"}]
    with pytest.raises(PlanError, match=r"1 x setup .*icml-preview-off: in the run, not planned"):
        assignments.check_against_run(plan(conditions=twice), launch(), TASKS)
    with pytest.raises(PlanError, match=r"1 x setup .*hip.*: in the run, not planned"):
        assignments.check_against_run(plan(conditions=named), launch(languages=["hip"]), TASKS)


def staged(folder: pathlib.Path, keys: dict[str, str], **lines_of_env: str) -> pathlib.Path:
    """A staged env setting launch variables ``lines_of_env`` and config ``keys`` under their launch names."""
    env_file = folder / ".env.s-on"
    text = {"SETUP": "s-on", "PROBLEMS_FILE": "p.jsonl", config.env_name("record.model"): "m"}
    text |= {config.env_name(dotted): value for dotted, value in keys.items()} | lines_of_env
    env_file.write_text("".join(f"{name}={value}\n" for name, value in text.items()), encoding="utf-8")
    return env_file


def test_the_canonical_form_holds_settings_and_no_credential_job_value_or_checkout_path(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "tree-1"
    env_file = staged(
        tmp_path,
        {"limits.cores": "7", "record.commit": "abc", "inference.extra_args": f"--chat-template={repo}/t.jinja"},
        SERPAPI_API_KEY="c0nfidential",
        KNOWLEDGE="isa",
        AGENT_NODES="3",
        AGENT_SUBMISSION_MODE="icml-preview-on",
        AGENT_AUTO_SUBMIT="off",
    )
    env = prepare.sourced(env_file, {"PATH": "/usr/bin:/bin"})
    found = setup_identity.of_staged(env_file, env, repo)

    assert "c0nfidential" not in json.dumps(found)
    assert (
        not {"limits.cores", "record.commit", "agent.nodes", "SETUP", "PROBLEMS_FILE", "SERPAPI_API_KEY"} & found.keys()
    )
    assert (found["KNOWLEDGE"], found["agent.submission_mode"]) == ("isa", '"icml-preview-on"')
    assert found["inference.extra_args"] == '"--chat-template=${HPCAGENT_BENCH_REPO}/t.jinja"'
    # A later job runs from another frozen copy, on another node, at another commit: the same setup.
    moved = staged(
        tmp_path / "..",
        {"record.commit": "def", "inference.extra_args": "--chat-template=/other/tree-2/t.jinja"},
        KNOWLEDGE="isa",
        AGENT_NODES="1",
        AGENT_SUBMISSION_MODE="icml-preview-on",
        AGENT_AUTO_SUBMIT="off",
    )
    again = setup_identity.of_staged(
        moved, prepare.sourced(moved, {"PATH": "/usr/bin:/bin"}), pathlib.Path("/other/tree-2")
    )
    assert setup_identity.differences(found, again) == []


def test_the_compiled_overlay_hands_every_setup_the_plan(tmp_path: pathlib.Path) -> None:
    (tmp_path / "k.txt").write_text("gemm\n", encoding="utf-8")
    path = tmp_path / "run.yaml"
    path.write_text(
        "run: {base: experiment, kernels: {file: k.txt}, models: [qwen38], repeat: 1, assignments: plan.yaml}\n",
        encoding="utf-8",
    )
    assert experiment.load_run(path).overlay_doc()["config"]["record"]["assignments"] == str(tmp_path / "plan.yaml")
    with pytest.raises(experiment.ExperimentCompileError, match=r"plan\.yaml"):
        experiment.check_plan(path)


REVISIONS = {"inference": {"model_revision": "a" * 40}, "agent": {"harness_version": "2.0.0"}}


def test_a_plan_generated_from_a_dry_run_admits_each_setup_of_its_joint_job_and_no_other(
    tmp_path: pathlib.Path,
) -> None:
    """The real submitter stages a preview pair as one joint job. The plan read off the staged setups must match what the
    job resolves for each, or every launch would be refused. The two arms trade places to show it still bites."""
    root = submitter.tree(tmp_path / "checkout")
    site = root / "experiments"
    done = submitter.submit(
        root,
        run={
            "kernels": {"file": "subset.txt"},
            "languages": ["hip"],
            "packets": ["icml-preview-on", "icml-preview-off"],
            "repeat": 2,
            "assignments": "plan.yaml",
            "scheduler": {"prepare": False, "launch": "joint"},
            "config": REVISIONS,
        },
    )
    assert done.returncode == 0, done.stderr
    base = {"PATH": os.environ["PATH"], "SCRATCH": "/scratch", "HPCAGENT_BENCH_REPO": str(root)}
    arms = {}
    for arm_name in ("on", "off"):
        env_file = site / f".env.wave-qwen38-hip-icml-preview-{arm_name}-subset"
        env = prepare.sourced(env_file, base)
        arms[arm_name] = (env["SETUP"], setup_identity.of_staged(env_file, env, root))
    planned = assignments.load_plan(
        assignments.generate(site / "run.yaml", "r1", "pilot", "cap", ["delivery"], arms, 10**6)
    )
    with pytest.raises(PlanError, match="is never replaced"):
        assignments.generate(site / "run.yaml", "r1", "pilot", "cap", ["delivery"], arms)

    job_env = next(path for path in (site / ".rendered").rglob("job.env"))
    env = prepare.sourced(job_env, base)
    resolved = tmp_path / "resolved"
    resolved.write_text("".join(f"{name}={env.get(name, '')}\n" for name in setup_identity.lines_of(job_env)))
    job = prepare.Setup(
        name=env["SETUP"],
        problems=job_env.with_name("problems.jsonl"),
        language="hip",
        env=prepare.without_config_names({**env, "RUN_DIR": str(tmp_path / "run")}),
        run=env_spec.freeze_job(resolved, tmp_path / "run.json"),
        settings=config.current(),
        repo=root,
    )
    split = prepare.split_fused(job, job_env, job_env.with_name("setups.json"))
    assert len(split) == 2
    found = {
        path.stem: setup_identity.of_run(
            path.with_suffix(".run.json"), path, prepare.sourced(path, {**base, **env}), root
        )
        for path in split
    }
    wave = problem_file.read_lines(job_env.with_name("problems.jsonl"))
    for name, resolved_settings in found.items():
        assignments.check_job(planned, name, resolved_settings, wave)
    one, other = found
    with pytest.raises(PlanError, match=r"agent\.submission_mode"):
        assignments.check_job(planned, one, found[other], wave)

    # What `owed run --class extend` appends to the env of the setup it continues.
    extension = tmp_path / ".env.extension"
    staged = (site / ".env.wave-qwen38-hip-icml-preview-on-subset").read_text(encoding="utf-8")
    for limit in (10**6, 10**6 + 1):
        raised = {"AGENT_TIMEOUT_SECONDS": str(limit)} | env_spec.limits_stamp(owed_classes.EXTENDED)
        lines = "".join(f"{name}={value}\n" for name, value in raised.items())
        extension.write_text(f"{staged}\n{lines}", encoding="utf-8")
        env = prepare.sourced(extension, base)
        resolved_settings = setup_identity.of_staged(extension, env, root)
        if limit == planned.final_time_limit_s:
            assignments.check_job(planned, env["SETUP"], resolved_settings, wave)
        else:
            with pytest.raises(PlanError, match=r"agent\.timeout_s"):
                assignments.check_job(planned, env["SETUP"], resolved_settings, wave)

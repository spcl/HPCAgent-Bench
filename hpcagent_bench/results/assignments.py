# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The assignment plan of a study (ICML B6): the file a run file names under ``run.assignments``, its expansion into
``assignments`` rows with deterministic, opaque ids, and their persistence before launch.

A plan crosses its conditions, tasks and repeats. Each (study revision, panel, task, condition, repeat) is one
assignment, written before the run is scheduled into ``<run dir>/assignments.db``, which ``merge_results`` folds into
the run's results DB first, so a run that never starts still holds its full planned denominator.

    hpcagent-bench results assignments RUNFILE --run-dir DIR
"""

import contextlib
import hashlib
import json
import math
import pathlib
from typing import Annotated

import pydantic
import yaml

from hpcagent_bench import run_file, run_layout
from hpcagent_bench.harness import results_schema, study_rows
from hpcagent_bench.harness.study_rows import Name, Policies

__all__ = [
    "AssignmentPlan",
    "PersistReport",
    "PlanError",
    "PlannedCondition",
    "PlannedTask",
    "assignment_id",
    "block_id",
    "declaration",
    "expand",
    "load_plan",
    "persist",
    "persist_run",
    "plan_path",
]


class PlanError(ValueError):
    """A plan that is invalid, or that does not match the run file naming it."""


class Strict(pydantic.BaseModel):
    """Unknown keys refused, immutable."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


class PlannedCondition(Strict):
    """One study arm and the setup it runs as."""

    condition: Name
    #: The setup name its episodes record (``episodes.setup``).
    setup: Name
    #: sha256 of the condition's canonical effective setup, computed by the plan's author.
    setup_hash: str
    #: B1: the preview policy of the arm; '' = not a B1 arm.
    feedback_policy: str = ""
    model: Name
    model_revision: str = ""
    harness: Name
    harness_revision: str = ""


class PlannedTask(Strict):
    """One task of the panel and its fingerprint when planned."""

    task: Name
    task_hash: str


class AssignmentPlan(Strict):
    """The plan file: every condition crossed with every task and repeat."""

    study_revision: Name
    panel: str
    budget_id: str
    #: When the plan was frozen (epoch ms): persisting the same plan again is a no-op.
    frozen_ms: Annotated[int, pydantic.Field(ge=0)]
    repeats: Annotated[int, pydantic.Field(ge=1)]
    #: The choices every assignment locks before the final inputs open: ``[delivery]``, or ``[delivery, selection]``
    #: for a study with a selector.
    policies: Policies
    conditions: Annotated[tuple[PlannedCondition, ...], pydantic.Field(min_length=1)]
    tasks: Annotated[tuple[PlannedTask, ...], pydantic.Field(min_length=1)]

    @pydantic.model_validator(mode="after")
    def distinct(self) -> "AssignmentPlan":
        for what, values in (
            ("condition", [c.condition for c in self.conditions]),
            ("setup", [c.setup for c in self.conditions]),
            ("task", [t.task for t in self.tasks]),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"a plan names each {what} once")
        return self


def digest(prefix: str, *parts: object) -> str:
    """``prefix`` and 32 hex of the sha256 of ``parts`` as canonical JSON: opaque and deterministic."""
    text = json.dumps(parts, separators=(",", ":"), ensure_ascii=False)
    return prefix + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def assignment_id(study_revision: str, panel: str, task: str, condition: str, repeat: int) -> str:
    """The opaque id of one assignment, from the frozen study revision and its panel, task, condition and repeat."""
    return digest("a-", study_revision, panel, task, condition, repeat)


def block_id(study_revision: str, panel: str, task: str, repeat: int) -> str:
    """The pairing block every condition of one (panel, task, repeat) shares."""
    return digest("b-", study_revision, panel, task, repeat)


def expand(plan: AssignmentPlan) -> list[study_rows.Assignment]:
    """Every assignment of ``plan``: conditions x tasks x repeats, in plan order."""
    return [
        study_rows.Assignment(
            assignment_id=assignment_id(plan.study_revision, plan.panel, task.task, arm.condition, repeat),
            study_revision=plan.study_revision,
            panel=plan.panel,
            task=task.task,
            task_hash=task.task_hash,
            condition=arm.condition,
            repeat=repeat,
            block_id=block_id(plan.study_revision, plan.panel, task.task, repeat),
            setup=arm.setup,
            setup_hash=arm.setup_hash,
            feedback_policy=arm.feedback_policy,
            model=arm.model,
            model_revision=arm.model_revision,
            harness=arm.harness,
            harness_revision=arm.harness_revision,
            budget_id=plan.budget_id,
            planned_ms=plan.frozen_ms,
        )
        for arm in plan.conditions
        for task in plan.tasks
        for repeat in range(1, plan.repeats + 1)
    ]


def declaration(plan: AssignmentPlan) -> study_rows.StudyPlan:
    """What ``plan`` declares for all its assignments."""
    return study_rows.StudyPlan(study_revision=plan.study_revision, panel=plan.panel, policies=plan.policies)


def load_plan(path: pathlib.Path) -> AssignmentPlan:
    """The plan file ``path`` (YAML or JSON); :class:`PlanError` naming the file when invalid."""
    try:
        return AssignmentPlan.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise PlanError(f"{path}: {exc}") from exc


class PersistReport(Strict):
    """What :func:`persist` did: assignments written, and assignments already stored identically."""

    db: str
    written: int
    unchanged: int


def persist(db: pathlib.Path, plan: AssignmentPlan) -> PersistReport:
    """Write ``plan``'s declaration and every assignment into the results DB ``db`` in one transaction. Idempotent: a stored identical
    row is left as it is; a stored row of the same id that differs raises :class:`results_merge.MergeConflict`."""
    written = unchanged = 0
    with contextlib.closing(results_schema.open_db(db, journal="DELETE")) as conn, conn:
        study_rows.record(conn, declaration(plan))
        for row in expand(plan):
            if study_rows.record(conn, row):
                written += 1
            else:
                unchanged += 1
    return PersistReport(db=str(db), written=written, unchanged=unchanged)


def plan_path(experiment_file: pathlib.Path, experiment: run_file.Experiment) -> pathlib.Path:
    """The plan file ``run.assignments`` names, a relative path starting at the experiment file's folder."""
    named = experiment.run.assignments
    if not named:
        raise PlanError(f"{experiment_file}: run.assignments names no plan file")
    path = pathlib.Path(named)
    return path if path.is_absolute() else experiment_file.parent / path


def check_against_run(plan: AssignmentPlan, experiment: run_file.Experiment, kernels: tuple[str, ...]) -> None:
    """Refuse a plan that is not exactly what the run file launches: a task, model or harness only one of them names, a
    number of conditions other than the setups the run crosses, or a repeat count the run file does not state alike."""
    run = experiment.run
    problems = []
    for what, planned, launched in (
        ("task", [t.task for t in plan.tasks], kernels),
        ("model", [c.model for c in plan.conditions], run.models),
        ("harness", [c.harness for c in plan.conditions], run.harnesses),
    ):
        problems += [f"{what} {name!r} is planned, the run has none" for name in sorted({*planned} - {*launched})]
        problems += [f"{what} {name!r} is in the run, the plan has none" for name in sorted({*launched} - {*planned})]
    setups = math.prod(map(len, (run.models, run.languages, run.packets, run.harnesses, run.temperatures)))
    if setups != len(plan.conditions):
        problems.append(f"the run crosses {setups} setups, the plan has {len(plan.conditions)} conditions")
    if run.repeat != plan.repeats:
        problems.append(f"repeats {plan.repeats} differs from run.repeat {run.repeat}")
    if problems:
        raise PlanError("; ".join(problems))


def persist_run(experiment_file: pathlib.Path, run_dir: pathlib.Path) -> PersistReport:
    """Persist the plan experiment file ``experiment_file`` names into ``run_dir``'s assignments DB, before launch."""
    from hpcagent_bench.cluster import experiment as compiler  # the site catalogs load only for a run file

    compiled = compiler.load_run(experiment_file)
    plan = load_plan(plan_path(experiment_file, compiled.experiment))
    check_against_run(plan, compiled.experiment, compiled.staged)
    return persist(run_dir / run_layout.ASSIGNMENTS_DB_NAME, plan)

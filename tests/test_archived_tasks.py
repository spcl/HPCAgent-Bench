# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the tasks of archived grades are worth at a later commit: a wrong mark keeps grades of broken inputs in a study,
or drops good ones."""

import csv
import pathlib

import pytest

from helpers.scripts.checks import archived_tasks, audit_inputs
from hpcagent_bench.categories import Preset

KERNEL = "gemm"
OTHER = "0" * 12


def record(distribution: str, *kinds: audit_inputs.Kind) -> audit_inputs.Record:
    case = audit_inputs.Case(kernel=KERNEL, datatype="float64", preset=Preset.S, distribution=distribution)
    audited = audit_inputs.Record(case=case, fingerprint="f", limit_s=1.0, memory_gb=1.0, unchecked=[])
    for kind in kinds:
        audited.add(kind, "C", "")
    return audited.close()


@pytest.fixture(scope="module", name="now")
def now_fixture() -> archived_tasks.Task:
    """The kernel's task at HEAD, as the commit's own code states it."""
    row = archived_tasks.Row(kernel=KERNEL, datatype="float64", task_hash=OTHER, sizes_hash=OTHER)
    (task,) = archived_tasks.tasks_at("HEAD", [row])
    assert task is not None
    return task


INSENSITIVE, DEAD = audit_inputs.Kind.INSENSITIVE_OUTPUT, audit_inputs.Kind.DEAD_INPUT


@pytest.mark.parametrize(
    ("moved", "audited", "records", "mark"),
    [
        (False, True, [record("public", INSENSITIVE)], archived_tasks.Mark.UNCHANGED),
        (True, True, [record("public")], archived_tasks.Mark.OLD_INPUTS_VALID),
        (True, True, [record("public", DEAD)], archived_tasks.Mark.OLD_INPUTS_VALID),
        (True, True, [record("public"), record("h2_positive", INSENSITIVE)], archived_tasks.Mark.OLD_INPUTS_VALID),
        (True, True, [record("public", INSENSITIVE)], archived_tasks.Mark.OLD_INPUTS_BROKEN),
        (True, False, [record("public", INSENSITIVE)], archived_tasks.Mark.NOT_AUDITED),
        (True, True, [], archived_tasks.Mark.NOT_AUDITED),
    ],
    ids=["same-task", "clean", "unread-input", "held-out-only", "broken", "audit-of-another-task", "no-audit"],
)
def test_a_row_is_marked_by_its_task_and_the_audit_of_that_very_task(
    now: archived_tasks.Task,
    moved: bool,
    audited: bool,
    records: list[audit_inputs.Record],
    mark: archived_tasks.Mark,
) -> None:
    old = now.model_copy(update={"task": "a" * 64}) if moved else now
    row = archived_tasks.Row(kernel=KERNEL, datatype="float64", task_hash=old.task[:12], sizes_hash=old.sizes[:12])
    then = old if audited else now.model_copy(update={"task": "b" * 64})
    added = archived_tasks.mark_of(row, now, then, records)
    assert (added["mark"], added["arguments"]) == (mark.value, "same" if audited else "unknown")


def test_a_changed_signature_is_named(now: archived_tasks.Task) -> None:
    """An old program cannot be called with an argument less."""
    old = now.model_copy(update={"task": "a" * 64, "arguments": ("unread", *now.arguments)})
    row = archived_tasks.Row(kernel=KERNEL, datatype="float64", task_hash=old.task[:12], sizes_hash=old.sizes[:12])
    assert archived_tasks.mark_of(row, now, old, [record("public")])["arguments"] == "changed"


def test_the_table_keeps_its_columns_and_names_what_changed(
    now: archived_tasks.Task, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table, audit = tmp_path / "kernels.tsv", tmp_path / "audit"
    lines = [("kernel", "runs", "datatype", "task_hash", "sizes_hash")]
    lines += [(KERNEL, "a", "float64", now.task[:12], sizes) for sizes in (now.sizes[:12], OTHER)]
    table.write_text("".join("\t".join(line) + "\n" for line in lines), encoding="utf-8")
    audit.mkdir()
    (audit / "shard.jsonl").write_text(record("public").model_dump_json() + "\n", encoding="utf-8")
    assert archived_tasks.main([str(table), "--commit", "HEAD", "--audit", str(audit), "--audited", "HEAD"]) == 0
    found = list(csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t"))
    assert [(row["runs"], row["mark"], row["changed"], row["arguments"]) for row in found] == [
        ("a", "unchanged", "", "same"),
        ("a", "changed, old inputs valid", "sizes", "same"),
    ]

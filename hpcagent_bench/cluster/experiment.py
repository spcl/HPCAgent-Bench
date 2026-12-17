#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile one experiment file (:mod:`hpcagent_bench.run_file`) for the launcher.

``python -m hpcagent_bench.cluster.experiment compile FILE --launch LAUNCH --overlay OVERLAY``

writes ``LAUNCH`` (shell assignments the launcher sources) and ``OVERLAY`` (typed YAML: the base, the staged kernels,
the models, the packets, the resources and the ``config`` keys the file sets). Every refusal names the file and the
field, before any staging or submission.
"""

import argparse
import contextlib
import dataclasses
import enum
import json
import pathlib
import shlex
import sys
from collections.abc import Mapping
from typing import Any, NotRequired, TypedDict

import yaml
from hpcagent_agent.coded import Coded

from hpcagent_bench import config, run_file
from hpcagent_bench.run_file import Experiment, ExperimentFileError

__all__ = [
    "Compiler",
    "ExperimentCompileError",
    "OverlayDoc",
    "compile_file",
    "config_leaves",
    "load_run",
    "main",
    "plugins_of",
    "resource_env",
    "scheduler_env",
    "setting_text",
]

#: An invalid experiment file (names its file and field).
ExperimentCompileError = ExperimentFileError

type YamlValue = None | bool | int | float | str | list[YamlValue] | dict[str | int, YamlValue]


class OverlayKernels(TypedDict):
    """The kernel selector and the names it resolved to."""

    tag: NotRequired[str]
    file: NotRequired[str]
    staged: list[str]


class OverlayDoc(TypedDict):
    """The typed YAML overlay the launcher reads."""

    base: str
    kernels: OverlayKernels
    models: list[str]
    packets: list[str]
    config: dict[str, Any]
    resources: dict[str, YamlValue]


def stage_kernels(path: pathlib.Path, kind: str, name: str) -> tuple[str, ...]:
    """Resolve the kernel selector now; a missing file or kernel fails the compile."""
    from hpcagent_bench import tags  # the tag registry loads only for a compile

    field = f"run.kernels.{kind}"
    try:
        if kind == "tag":
            return tuple(tags.kernels_of(name))
        candidate = pathlib.Path(name)
        if not candidate.is_absolute():
            candidate = path.parent / candidate
        if not candidate.is_file():
            raise ExperimentCompileError(f"{path}: {field}: no kernels file {str(candidate)!r}")
        # An owed list lines each ``<kernel> [<slot>]`` (results.owed.Run.line): the slot is an integer >= 1.
        names: list[str] = []
        for token in tags.split_names(candidate.read_text(encoding="utf-8")):
            parts = token.split()
            if len(parts) == 1 or (len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= 1):
                names.append(parts[0])
            else:
                raise ExperimentCompileError(
                    f"{path}: {field}: bad line {token!r} in {candidate}: want <kernel> [<slot> >= 1]"
                )
        return tuple(tags.stems(tags.kernel_keys(names, str(candidate))))
    except (KeyError, ValueError, OSError) as exc:
        if isinstance(exc, ExperimentCompileError):
            raise
        raise ExperimentCompileError(f"{path}: {field}: {exc.args[0] if isinstance(exc, KeyError) else exc}") from exc


def env_text_of(validated: object) -> str:
    """A validated config value as env text (``${...}`` passes through verbatim, a coded list is comma-separated)."""
    if validated is None:
        return "null"
    if isinstance(validated, bool):
        return "true" if validated else "false"
    if isinstance(validated, (int, str)):
        return str(validated)
    if isinstance(validated, float):
        return repr(validated)
    if isinstance(validated, Coded):
        return validated.text
    if isinstance(validated, enum.Enum):
        return validated.name
    if isinstance(validated, (list, tuple)) and all(isinstance(item, Coded) for item in validated):
        return ",".join(item.text for item in validated if isinstance(item, Coded))
    if isinstance(validated, (list, tuple, Mapping)):
        return json.dumps(config.jsonable(validated), sort_keys=True)
    raise ValueError(f"no env text for {validated!r}")


def same_value(first: object, second: object) -> bool:
    """Whether two validated config values agree (coded members compare by text)."""
    if isinstance(first, Coded) or isinstance(second, Coded):
        return config.jsonable(first) == config.jsonable(second)
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return len(first) == len(second) and all(
            key in second and same_value(item, second[key]) for key, item in first.items()
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(same_value(a, b) for a, b in zip(first, second, strict=True))
    return bool(first == second)


def setting_text(dotted: str, value: object) -> str:
    """``value`` as the launch text of config leaf ``dotted``, validated."""
    return env_text_of(config.validate_value(dotted, value))


def config_leaves(tree: Mapping[str, Any], prefix: str = "") -> list[tuple[str, object]]:
    """``(dotted key, value)`` of every leaf of a validated ``config`` tree, in file order."""
    leaves: list[tuple[str, object]] = []
    for key, item in tree.items():
        dotted = f"{prefix}{key}"
        if dotted in config.FIELDS:
            leaves.append((dotted, item))
        else:
            leaves += config_leaves(item, f"{dotted}.")
    return leaves


#: Run-selection keys the launch names (``run.<key>`` -> its shell name) when the file sets them.
RUN_PINS: dict[str, str] = {
    "offload": "OFFLOAD",
    "offload_residency": "OFFLOAD_RESIDENCY",
    "experiment": "EXPERIMENT",
    "record_study": "RECORD_STUDY",
    "stamp": "STAMP",
    "setup_suffix": "SETUP_SUFFIX",
    "libraries_of": "LIBRARIES_OF",
    "repeat": "REPEAT",
    "endpoint_file": "ENDPOINT_FILE",
}
#: Scheduler keys the launcher always reads from the compiled file: no shell fallback stands in for one.
LAUNCHER_KNOBS: tuple[str, ...] = (
    "fused_min_left_seconds",
    "fused_poll_seconds",
    "fused_release_grace_seconds",
    "fused_reassign",
    "fused_inbox",
    "fused_note_file",
)
#: The legacy switches one release accepts and maps to ``scheduler.launch``.
LEGACY_LAUNCH_KEYS: tuple[str, ...] = ("fused", "joint")

#: Node counts of ``resources`` the launch names under their own shell names.
NODE_PINS: dict[str, str] = {
    "agents_per_node": "AGENTS_PER_NODE",
    "agent_nodes": "AGENT_NODES",
    "judge_nodes": "JUDGE_NODES",
}


def resource_env(key: str) -> str:
    """The env name a ``resources`` key pins."""
    return (
        NODE_PINS.get(key)
        or {
            "gpus_per_node": "HPCAGENT_BENCH_JOB_GPUS_PER_NODE",
            "hardware": "HPCAGENT_BENCH_HARDWARE",
            "mem": "HPCAGENT_BENCH_JOB_MEM",
            "agent_memory_gb": "AGENT_MEMORY_CAP_GB",
            "agent_cpus": "HPCAGENT_BENCH_AGENT_CPUS",
            "container_memory": "HPCAGENT_BENCH_CONTAINER_MEMORY",
            "container_cpus": "HPCAGENT_BENCH_CONTAINER_CPUS",
            "image_flavor": "CE_IMAGE_FLAVOR",
            "image_release": "CE_IMAGE_RELEASE",
        }[key]
    )


def scheduler_env(key: str) -> str:
    """The env name a ``scheduler`` key pins."""
    return {
        "system": "HPCAGENT_BENCH_SYSTEM",
        "account": "SBATCH_ACCOUNT",
        "partition": "SBATCH_PARTITION",
        "time": "TIME_LIMIT",
    }.get(key, key.upper())


def shell_value(value: object) -> str:
    """A pinned value as launch text (a switch as 0 or 1, null as empty: the launcher's default)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


@dataclasses.dataclass(frozen=True, slots=True)
class Compiler:
    """The validated experiment file and the kernels its selector resolved to."""

    source: pathlib.Path
    experiment: Experiment
    staged: tuple[str, ...]

    @property
    def kernels(self) -> tuple[str, str]:
        """``("tag" | "file", name)``."""
        selector = self.experiment.run.kernels
        return ("tag", selector.tag) if selector.tag else ("file", selector.file)

    def launch_lines(self, kernels_file: pathlib.Path | None = None) -> list[str]:
        """Shell assignments (``KEY=<shlex.quote(value)>``) the launcher sources: the base, kernels and models always,
        every other key when the file sets it to a value (null and empty keep the launcher's default)."""
        run = self.experiment.run
        values = run.model_dump()
        kind, name = self.kernels
        kernels_name = str(kernels_file) if kernels_file is not None else name
        lines = [
            f"BASE={shlex.quote(run.base)}",
            # The explicit selector must not inherit another selector from the submitter's environment.
            f"TAG={shlex.quote(name if kind == 'tag' else '')}",
            f"KERNELS_FILE={shlex.quote(kernels_name if kind == 'file' else '')}",
            f"MODELS={shlex.quote(' '.join(run.models))}",
        ]
        for key in ("languages", "packets", "harnesses", "temperatures"):
            if key in run.model_fields_set:
                lines.append(f"{key.upper()}={shlex.quote(' '.join(values[key]))}")
        for key, shell in RUN_PINS.items():
            if key in run.model_fields_set and values[key] not in (None, ""):
                lines.append(f"{shell}={shlex.quote(shell_value(values[key]))}")
        resources = self.experiment.resources.model_dump()
        for key in sorted(self.experiment.resources.model_fields_set):
            if resources[key] not in (None, ""):
                lines.append(f"{resource_env(key)}={shlex.quote(shell_value(resources[key]))}")
        scheduler = self.experiment.scheduler.model_dump()
        for key in sorted(self.experiment.scheduler.model_fields_set):
            # The mode and the launcher knobs are always emitted below, from their resolved values: a
            # shell export of one cannot survive a compile whose YAML omits it.
            if key == "launch" or key in LAUNCHER_KNOBS or key in LEGACY_LAUNCH_KEYS:
                continue
            if scheduler[key] not in (None, ""):
                lines.append(f"{scheduler_env(key)}={shlex.quote(shell_value(scheduler[key]))}")
        lines.append(f"LAUNCH={shlex.quote(self.experiment.scheduler.launch_mode)}")
        for key in LAUNCHER_KNOBS:
            lines.append(f"{scheduler_env(key)}={shlex.quote(shell_value(scheduler[key]))}")
        for dotted, value in sorted(self.changed_config()):
            lines.append(f"{config.env_name(dotted)}={shlex.quote(setting_text(dotted, value))}")
        if run.plugins:
            lines.append(f"PLUGINS={shlex.quote(str(run_file.plugins_path(run.plugins)))}")
        return lines

    def changed_config(self) -> list[tuple[str, object]]:
        """The ``config`` leaves whose value differs from config.yaml's: only these are pinned over the setup env,
        so a file written from the template keeps the experiments.yaml values of every key it leaves alone."""
        return [
            (dotted, value)
            for dotted, value in config_leaves(self.experiment.config)
            if not same_value(config.validate_value(dotted, value), config.default_value(dotted))
        ]

    def overlay_doc(self) -> OverlayDoc:
        """The overlay YAML doc. Its ``config`` holds the leaves of :meth:`changed_config` alone, the keys a setup pins
        over its env."""
        changed: dict[str, Any] = {}
        for dotted, value in self.changed_config():
            config.nest(changed, dotted, value)
        kind, name = self.kernels
        kernels: OverlayKernels = (
            {"tag": name, "staged": sorted(self.staged)}
            if kind == "tag"
            else {"file": name, "staged": sorted(self.staged)}
        )
        resources = self.experiment.resources.model_dump()
        return {
            "base": self.experiment.run.base,
            "kernels": kernels,
            "models": list(self.experiment.run.models),
            "packets": list(self.experiment.run.packets),
            "config": changed,
            "resources": {
                key: resources[key]
                for key in sorted(self.experiment.resources.model_fields_set)
                if resources[key] not in (None, "")
            },
        }


def plugins_of(path: pathlib.Path) -> pathlib.Path | None:
    """The pins file experiment file ``path`` names under ``run.plugins``, resolved; None when it names none. Read
    ahead of the whole file's validation: the packets and tuners it names may come from those plugins."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    run = raw.get("run") if isinstance(raw, dict) else None
    plugins = run.get("plugins", "") if isinstance(run, dict) else ""
    if not isinstance(plugins, str):
        raise ExperimentCompileError(f"{path}:\n  run.plugins: must be the path of a pins file")
    if not plugins:
        return None
    pins = run_file.plugins_path(plugins)
    # A workspace plugin folder holding plugin.yaml names itself; no pins file or publishing needed.
    if not pins.is_file() and not (pins.is_dir() and (pins / "plugin.yaml").is_file()):
        raise ExperimentCompileError(f"{path}:\n  run.plugins: no pins file or plugin folder {str(pins)!r}")
    return pins


def load_run(path: pathlib.Path) -> Compiler:
    """Validate experiment file ``path`` and resolve its kernels."""
    experiment = run_file.load(path)
    kind = "tag" if experiment.run.kernels.tag else "file"
    name = experiment.run.kernels.tag or experiment.run.kernels.file
    return Compiler(source=path, experiment=experiment, staged=stage_kernels(path, kind, name))


def compile_file(path: pathlib.Path, launch: pathlib.Path, overlay: pathlib.Path) -> Compiler:
    """Compile ``path`` to ``launch`` (shell), ``overlay`` (typed YAML) and a frozen kernel list."""
    compiler = load_run(path)
    # The source list's basename names setup suffixes; the launcher reads only this private copy.
    kernels_file = launch.parent / "kernels" / pathlib.Path(compiler.kernels[1]).name
    try:
        lines = compiler.launch_lines(kernels_file)
        overlay_text = yaml.safe_dump(compiler.overlay_doc(), default_flow_style=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ExperimentCompileError(f"{path}: config: cannot serialize: {exc}") from exc
    written: list[pathlib.Path] = []
    try:
        launch.parent.mkdir(parents=True, exist_ok=True)
        overlay.parent.mkdir(parents=True, exist_ok=True)
        if compiler.kernels[0] == "file":
            kernels_file.parent.mkdir(parents=True, exist_ok=True)
            kernels_file.write_text("".join(f"{name}\n" for name in compiler.staged), encoding="utf-8")
            written.append(kernels_file)
        launch.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(launch)
        overlay.write_text(overlay_text, encoding="utf-8")
        written.append(overlay)
    except OSError as exc:
        for staged_file in written:
            with contextlib.suppress(OSError):
                staged_file.unlink()
        raise ExperimentCompileError(f"{path}: cannot stage outputs: {exc}") from exc
    return compiler


def main(argv: list[str] | None = None) -> int:
    """``experiment compile FILE --launch LAUNCH --overlay OVERLAY`` and ``experiment plugins FILE``."""
    parser = argparse.ArgumentParser(prog="python -m hpcagent_bench.cluster.experiment", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    do = sub.add_parser("compile", help="compile an experiment file to launch + overlay")
    do.add_argument("file", type=pathlib.Path, help="the experiment file")
    do.add_argument("--launch", required=True, type=pathlib.Path, help="shell assignments to write")
    do.add_argument("--overlay", required=True, type=pathlib.Path, help="typed YAML overlay to write")
    where = sub.add_parser("plugins", help="print the pins file an experiment file names (nothing when none)")
    where.add_argument("file", type=pathlib.Path, help="the experiment file")
    args = parser.parse_args(argv)
    try:
        if args.command == "plugins":
            pins = plugins_of(args.file)
            print(pins if pins is not None else "")
        else:
            compiler = compile_file(args.file, args.launch, args.overlay)
            run = compiler.experiment.run
            print(f"compiled {args.file}: base={run.base} kernels={len(compiler.staged)} models={len(run.models)}")
            if any(key in compiler.experiment.scheduler.model_fields_set for key in LEGACY_LAUNCH_KEYS):
                print("deprecated scheduler.fused/scheduler.joint: accepted for one release; use scheduler.launch")
            print(f"staged launch -> {args.launch}")
            print(f"staged overlay -> {args.overlay}")
    except ExperimentCompileError as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

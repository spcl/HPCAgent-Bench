#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile one experiment file (:mod:`hpcagent_bench.run_file`) for the launcher.

``python -m hpcagent_bench.cluster.experiment compile FILE --launch LAUNCH --overlay OVERLAY``

writes ``LAUNCH`` (every effective run, resource and scheduler value as shell assignments the launcher sources) and
``OVERLAY`` (typed YAML holding the file's ``config`` keys alone -- its only configuration channel). Every refusal
names the file and the field, before any staging or submission.
"""

import argparse
import contextlib
import dataclasses
import pathlib
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from typing import Any, TypedDict

import yaml
from hpcagent_agent import run_config, yaml_file
from hpcagent_agent.coded import Coded

from hpcagent_bench import config, paths, run_file
from hpcagent_bench.cluster import env_spec
from hpcagent_bench.cluster.site_schema import ENGINE_NAMES, SHELL_NAMES
from hpcagent_bench.run_file import Experiment, ExperimentFileError

__all__ = [
    "Compiler",
    "ExperimentCompileError",
    "OverlayDoc",
    "checked_out_plugins",
    "compile_file",
    "config_leaves",
    "load_run",
    "main",
    "plugins_of",
    "resource_env",
    "run_keys",
    "scheduler_env",
    "setting_text",
]

#: An invalid experiment file (names its file and field).
ExperimentCompileError = ExperimentFileError


class OverlayDoc(TypedDict):
    """The typed YAML overlay the launcher reads: the file's ``config`` keys, and nothing else."""

    config: dict[str, Any]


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


def setting_text(dotted: str, value: object) -> str:
    """``value`` validated as config leaf ``dotted``, as launch text: null ``null``, coded choices comma-separated,
    another list or a map JSON, a whole float without its ``.0`` (shell arithmetic refuses one)."""
    validated = config.validate_value(dotted, value)
    if validated is None:
        return "null"
    if isinstance(validated, (list, tuple)) and all(isinstance(item, Coded) for item in validated):
        return ",".join(item.text for item in validated if isinstance(item, Coded))
    plain = config.jsonable(validated)
    return env_spec.number_text(plain) if isinstance(plain, float) else run_config.shell_text(plain)


def config_leaves(tree: Mapping[str, Any], prefix: str = "") -> list[tuple[str, object]]:
    """``(dotted key, value)`` of every leaf of a ``config`` tree, in file order; an unknown key is refused by name."""
    leaves: list[tuple[str, object]] = []
    for key, item in tree.items():
        dotted = f"{prefix}{key}"
        if dotted in config.FIELDS:
            leaves.append((dotted, item))
        elif any(field.startswith(f"{dotted}.") for field in config.FIELDS):
            if not isinstance(item, Mapping):
                raise ExperimentCompileError(f"config.{dotted}: names a section: give its keys")
            leaves += config_leaves(item, f"{dotted}.")
        else:
            raise ExperimentCompileError(f"config.{dotted}: unknown config key")
    return leaves


#: One ``${NAME}`` reference in serialized shell text (a capturing group so :meth:`re.split` keeps it); only these
#: expand when the launcher sources the text.
REFERENCE = re.compile(r"(\$\{[A-Za-z_][A-Za-z0-9_]*\})")


def quoted(text: str) -> str:
    """``text`` shell-quoted, its ``${NAME}`` references left to expand."""
    return "".join(part if REFERENCE.fullmatch(part) else shlex.quote(part) for part in REFERENCE.split(text) if part)


def overlay_settings(path: pathlib.Path) -> list[str]:
    """The overlay's config keys as ``HPCAGENT_BENCH_<KEY>=<shell text>`` lines, in file order; one serializer, so
    the launcher pins a value exactly as the compiler wrote it. A key a script reads under a name of its own
    (:data:`site_schema.SHELL_NAMES`, :data:`site_schema.ENGINE_NAMES` for each engine, the variables of
    ``inference.engine_env``) is pinned under both, else the script keeps the base experiment's value."""
    try:
        doc = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml_file.UniqueKeyLoader) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ExperimentCompileError(f"overlay {path}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("config", {}), Mapping):
        raise ExperimentCompileError(f"overlay {path}: config: must be a mapping")
    lines = []
    for dotted, value in config_leaves(doc["config"]):
        text = setting_text(dotted, value)
        lines.append(f"{config.env_name(dotted)}={quoted(text)}")
        # record_identity.sh alone writes the row identity, and a key is never pinned.
        if dotted in SHELL_NAMES and not dotted.startswith("record.") and dotted != "inference.api_key":
            script_text = shell_value(value) if value is None or isinstance(value, bool) else text
            lines.append(f"{SHELL_NAMES[dotted]}={quoted(script_text)}")
        if dotted in ENGINE_NAMES:
            # The setup's engine is not known here, and no engine reads another one's name. The submit reads these lines
            # without a shell, so they are quoted as env_spec writes the layers'.
            lines += [f"{name}={env_spec.shell_text(text)}" for name in ENGINE_NAMES[dotted].values()]
        if dotted == "inference.engine_env" and isinstance(value, Mapping):
            lines += [f"{name}={quoted(str(item))}" for name, item in value.items()]
    return lines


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


#: Names submit.sh deliberately leaves to the submitter: the billing account (a submitter identity, not an experiment
#: setting) and the two plugin-interface names it unsets separately below the generated list.
RUN_KEY_EXCEPTIONS = frozenset({"SBATCH_ACCOUNT", "ENV_ONLY", "HPCAGENT_BENCH_USER_PLUGIN_DIRS"})


def run_keys() -> tuple[str, ...]:
    """Every env name submit.sh drops before sourcing the compiled launch, generated from the schema: all
    ``Scheduler``, ``Resources``, run pin and node pin names, plus every ``systems.py`` field and extra, minus
    :data:`RUN_KEY_EXCEPTIONS`."""
    from hpcagent_bench.cluster import systems

    names = {scheduler_env(key) for key in run_file.Scheduler.model_fields}
    names |= {resource_env(key) for key in run_file.Resources.model_fields}
    names |= (
        set(RUN_PINS.values())
        | set(NODE_PINS.values())
        | {"BASE", "MODELS", "LANGUAGES", "PACKETS", "HARNESSES", "TEMPERATURES", "PLUGINS", "TAG", "KERNELS_FILE"}
    )
    names |= {field[1] for field in systems.FIELDS.values()}
    names |= {extra[1] for extra in systems.EXTRAS.values()}
    return tuple(sorted(names - RUN_KEY_EXCEPTIONS))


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
        """Every effective value as ``KEY=<text>`` the launcher sources, so it reads a plain ``${KEY}``: a field
        with no value (null or empty) is an explicit empty assignment. A config key is never pinned here -- the
        overlay's ``config`` is its only channel. ``HARNESSES`` stays empty unless the file names it, so a packet
        can still adopt its own harness."""
        run = self.experiment.run
        values = run.model_dump()
        kind, name = self.kernels
        kernels_name = str(kernels_file) if kernels_file is not None else name
        lines = [
            f"BASE={shlex.quote(values['base'])}",
            # The explicit selector must not inherit another selector from the submitter's environment.
            f"TAG={shlex.quote(name if kind == 'tag' else '')}",
            f"KERNELS_FILE={shlex.quote(kernels_name if kind == 'file' else '')}",
            f"MODELS={shlex.quote(' '.join(values['models']))}",
            f"PLUGINS={shlex.quote(str(run_file.plugins_path(values['plugins'])) if values['plugins'] else '')}",
        ]
        for key in ("languages", "packets", "temperatures"):
            lines.append(f"{key.upper()}={shlex.quote(' '.join(values[key]))}")
        lines.append(
            "HARNESSES=" + shlex.quote(" ".join(values["harnesses"]) if "harnesses" in run.model_fields_set else "")
        )
        for key, shell in RUN_PINS.items():
            lines.append(f"{shell}={shlex.quote(shell_value(values[key]))}")
        resources = self.experiment.resources.model_dump()
        for key in run_file.Resources.model_fields:
            lines.append(f"{resource_env(key)}={shlex.quote(shell_value(resources[key]))}")
        scheduler = self.experiment.scheduler.model_dump()
        for key in run_file.Scheduler.model_fields:
            lines.append(f"{scheduler_env(key)}={shlex.quote(shell_value(scheduler[key]))}")
        return lines

    def changed_config(self) -> list[tuple[str, object]]:
        """The ``config`` leaves the file names: presence makes a key explicit, whatever its value, so a file can
        restore a config.yaml default over a site or protocol value."""
        return config_leaves(self.experiment.config)

    def overlay_doc(self) -> OverlayDoc:
        """The overlay YAML doc: the config leaves the file names and its assignment plan, nested by section."""
        changed: dict[str, Any] = {}
        for dotted, value in self.changed_config():
            config.nest(changed, dotted, value)
        if self.experiment.run.assignments:
            config.nest(
                changed, "record.assignments", str(run_file.assignments_path(self.source, self.experiment).resolve())
            )
        return {"config": changed}


def plugins_of(path: pathlib.Path) -> pathlib.Path | None:
    """The pins file experiment file ``path`` names under ``run.plugins``, resolved; None when it names none. Read
    ahead of the whole file's validation: the packets and tuners it names may come from those plugins."""
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml_file.UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ExperimentCompileError(f"{path}: {exc}") from exc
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


def checked_out_plugins(path: pathlib.Path) -> str:
    """The plugin folders of experiment file ``path``, ``:``-joined, fetched where ``submit.sh`` fetches them; "" when it
    names none."""
    pins = plugins_of(path)
    if pins is None:
        return ""
    script = paths.repo_root() / "helpers" / "scripts" / "user_plugins.py"
    if not script.is_file():
        raise ExperimentCompileError(f"{path}:\n  run.plugins: only a checkout can fetch plugins (no {script})")
    dest = paths.EXPERIMENTS_DIR / ".rendered" / "user-plugins"
    command = [sys.executable, str(script), "--pins", str(pins), "checkout", str(dest)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ExperimentCompileError(f"{path}:\n  run.plugins: {done.stderr.strip()}")
    return done.stdout.strip()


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


def check_plan(path: pathlib.Path) -> None:
    """Refuse experiment file ``path`` when it names an assignment plan and launches other than it."""
    from hpcagent_bench.results import assignments  # imports this package's env_spec, which reads the site catalogs

    compiler = load_run(path)
    if not compiler.experiment.run.assignments:
        return
    try:
        plan = assignments.load_plan(run_file.assignments_path(path, compiler.experiment))
        assignments.check_against_run(plan, compiler.experiment, compiler.staged)
    except assignments.PlanError as exc:
        raise ExperimentCompileError(f"{path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    """``experiment compile FILE --launch LAUNCH --overlay OVERLAY``, ``plugins FILE``, ``check-plan FILE``,
    ``settings OVERLAY`` and ``run-keys`` (the generated submit.sh name list)."""
    parser = argparse.ArgumentParser(prog="python -m hpcagent_bench.cluster.experiment", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    do = sub.add_parser("compile", help="compile an experiment file to launch + overlay")
    do.add_argument("file", type=pathlib.Path, help="the experiment file")
    do.add_argument("--launch", required=True, type=pathlib.Path, help="shell assignments to write")
    do.add_argument("--overlay", required=True, type=pathlib.Path, help="typed YAML overlay to write")
    where = sub.add_parser("plugins", help="print the pins file an experiment file names (nothing when none)")
    where.add_argument("file", type=pathlib.Path, help="the experiment file")
    held = sub.add_parser("check-plan", help="refuse an experiment file that launches other than its assignment plan")
    held.add_argument("file", type=pathlib.Path, help="the experiment file")
    settings = sub.add_parser("settings", help="print the overlay's config as sourced shell assignments")
    settings.add_argument("overlay", type=pathlib.Path, help="the compiled overlay YAML")
    sub.add_parser("run-keys", help="print submit.sh's generated RUN_KEYS array")
    args = parser.parse_args(argv)
    try:
        if args.command == "plugins":
            pins = plugins_of(args.file)
            print(pins if pins is not None else "")
        elif args.command == "check-plan":
            check_plan(args.file)
        elif args.command == "settings":
            print("\n".join(overlay_settings(args.overlay)))
        elif args.command == "run-keys":
            print(" ".join(run_keys()))
        else:
            compiler = compile_file(args.file, args.launch, args.overlay)
            run = compiler.experiment.run
            print(f"compiled {args.file}: base={run.base} kernels={len(compiler.staged)} models={len(run.models)}")
            print(f"staged launch -> {args.launch}")
            print(f"staged overlay -> {args.overlay}")
    except ExperimentCompileError as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

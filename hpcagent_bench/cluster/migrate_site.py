# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot converter of a site ``experiments.yaml`` from the env form to the config form.

    hpcagent-bench experiment migrate-site OLD NEW

The old form named settings by launch variable (``env:`` maps of ``INFERENCE_MODE: replicas``); the new one names
``config.yaml`` keys (``config:`` maps of ``inference.mode: replicas``). Every line of an env table is rewritten in
place, comments and blank lines kept: a name becomes its dotted key (:data:`hpcagent_bench.cluster.site_schema.SHELL_NAMES`,
or ``HPCAGENT_BENCH_<KEY>`` read as ``<key>``), a value is read as the launch file spelled it and written as the key's
type (``[low, medium]`` as ``"low medium"``, ``"[1,2,4]"`` as ``[1, 2, 4]``), the third-party engine variables
(``SGLANG_*``, ``AITER_*``, ``NCCL_*``, ``VLLM_*``) gather under ``inference.engine_env``, and ``HPCAGENT_BENCH_SYSTEM`` of a
hardware becomes its ``system``. A name that is none of these is refused with its line, and nothing is written.
The result is validated as a site file before the command returns."""

import argparse
import dataclasses
import json
import os
import pathlib
import re
import sys
from typing import Any

import pydantic
import yaml
from hpcagent_agent import yaml_file

from hpcagent_bench import config, run_file
from hpcagent_bench.cluster import site_schema, systems

__all__ = ["MigrateError", "convert", "main", "migrate"]

#: A mapping line: its indent, key and the text after the colon.
LINE = re.compile(r"^(?P<indent> *)(?P<key>[^\s#:][^:]*?):(?P<rest>(?:\s.*)?)$")
#: The tables that hold env entries, by the key path of the table: ``site``, ``<section>.<name>.env``, and the
#: ``models.<model>`` of a hardware or an experiment.
ENV_SECTIONS = ("layer", "model", "hardware", "experiment", "bench")
#: A plain YAML scalar this converter writes unquoted.
PLAIN = re.compile(r"^[A-Za-z0-9_./+-][A-Za-z0-9_./:+-]*$")
YAML_WORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "~"})


class MigrateError(ValueError):
    """A site file the converter cannot convert or whose result is no valid site file."""


def inverse_names() -> dict[str, str]:
    """Old env name -> the dotted key it stands for."""
    names = {legacy: dotted for dotted, legacy in site_schema.SHELL_NAMES.items()}
    for dotted, engines in site_schema.ENGINE_NAMES.items():
        names |= dict.fromkeys(engines.values(), dotted)
    names |= {config.env_name(dotted): dotted for dotted in config.FIELDS}
    return names


def table_kind(path: tuple[str, ...]) -> str | None:
    """What kind of env table the mapping at key ``path`` is: ``site``, ``env`` (a layer's, model's, hardware's, experiment's
    or bench's ``env:``) or ``models`` (a hardware's or an experiment's per-model map); None for anything else."""
    if path == ("site",):
        return "site"
    if len(path) == 3 and path[0] in ENV_SECTIONS and path[2] == "env":
        return "env"
    if len(path) == 4 and path[0] in ("hardware", "experiment") and path[2] == "models":
        return "models"
    return None


def split_comment(rest: str) -> tuple[str, str]:
    """``rest`` (the text after a key's colon) as its value text and its trailing comment (with its leading spaces)."""
    quote = ""
    for index, char in enumerate(rest):
        if quote:
            if char == "\\" and quote == '"':
                continue
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or rest[index - 1].isspace()):
            start = index
            while start > 0 and rest[start - 1].isspace():
                start -= 1
            return rest[:start].strip(), rest[start:]
    return rest.strip(), ""


#: Old launch names that are fields of a ``systems.yaml`` entry, by the field they stand for.
SYSTEM_FACTS = {"HPCAGENT_BENCH_LOGIN_HOST": "login_host", "HPCAGENT_BENCH_SSH_JUMP": "ssh_jump"}


def old_text(value: object) -> str:
    """An old env value as the text the launch file held (``shell_text`` of the old form)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def inline(value: object) -> str:
    """``value`` as one YAML flow scalar or collection."""
    if isinstance(value, str):
        if PLAIN.match(value) and value.lower() not in YAML_WORDS and not re.fullmatch(r"[-+.0-9eE:_]+", value):
            return value
        return json.dumps(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return json.dumps(value)


@dataclasses.dataclass(slots=True)
class Table:
    """An env table being rewritten: where it ends and what it collects."""

    indent: int
    kind: str
    path: tuple[str, ...]
    #: Output index after the table's last entry.
    end: int
    entry_indent: int = 0
    seen: dict[str, str] = dataclasses.field(default_factory=dict)
    engine_env: dict[str, str] = dataclasses.field(default_factory=dict)
    system: str | None = None
    #: The system entry's site facts a table spells (line number, field, text): they belong to ``systems.yaml``.
    facts: list[tuple[int, str, str]] = dataclasses.field(default_factory=list)


class Converter:
    """Rewrites one site file's text."""

    def __init__(self, text: str, source: str) -> None:
        self.lines = text.splitlines()
        self.source = source
        self.names = inverse_names()
        self.out: list[str] = []
        self.errors: list[str] = []

    def fail(self, number: int, message: str) -> None:
        self.errors.append(f"{self.source}:{number}: {message}")

    def entry(self, table: Table, number: int, name: str, value: object) -> str | None:
        """The converted line body (``dotted: value``) for old entry ``name``, None when it was collected or refused."""
        where = ".".join(table.path)
        if name in site_schema.LIMIT_OVERRIDE_KEYS:
            self.fail(number, f"{name}: limits are fixed per experiment, never per episode or retry")
            return None
        if name == "HPCAGENT_BENCH_SYSTEM" and table.path[:1] == ("hardware",):
            table.system = old_text(value)
            return None
        if name in SYSTEM_FACTS:
            table.facts.append((number, SYSTEM_FACTS[name], old_text(value)))
            return None
        dotted = self.names.get(name)
        if dotted is None:
            if name.startswith(site_schema.ENGINE_ENV_PREFIXES):
                table.engine_env[name] = old_text(value)
                return None
            self.fail(number, f"{name}: neither a config key nor an engine variable (in {where})")
            return None
        if dotted in table.seen:
            self.fail(number, f"{name} and {table.seen[dotted]} are one key now ({dotted}) and {where} sets both")
            return None
        table.seen[dotted] = name
        try:
            if dotted == "agent.effort_ladder":  # the old text was space-separated rungs
                return f"{dotted}: {inline(old_text(value).replace(',', ' ').split())}"
            typed = config.jsonable(run_file.launch_value(dotted, old_text(value)))
        except (run_file.ExperimentFileError, pydantic.ValidationError, ValueError) as exc:
            self.fail(number, f"{name}: {exc}")
            return None
        return f"{dotted}: {inline(typed)}"

    def flush(self, table: Table) -> None:
        """Write what ``table`` collected (its engine variables, its hardware ``system``) after its last entry; a site
        fact the system entry already holds is dropped, any other is refused (``systems.yaml`` owns them)."""
        extra: list[str] = []
        entry = systems.load_systems(os.environ).get(table.system or "")
        for number, field, text in table.facts:
            held = None if entry is None else entry.given().get(field)
            if held is None or str(held) != text:
                self.fail(
                    number,
                    f"{field} {text!r} is a systems.yaml field: set it on the entry of "
                    f"{table.system or 'its system'} (it holds {held!r}), not in the site file",
                )
        pad = " " * table.entry_indent
        if table.engine_env:
            extra.append(f"{pad}inference.engine_env:")
            extra += [f"{pad}  {name}: {json.dumps(text)}" for name, text in table.engine_env.items()]
        if table.system is not None:
            # a hardware's `system:` is a field of the hardware, one level above its env table
            extra.append(f"{' ' * table.indent}system: {inline(table.system)}")
        self.out[table.end : table.end] = extra

    def run(self) -> str:
        """The converted text."""
        stack: list[tuple[int, str]] = []
        table: Table | None = None
        for number, raw in enumerate(self.lines, start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                self.out.append(raw)
                continue
            match = LINE.match(raw)
            if match is None:
                self.out.append(raw)
                continue
            indent, key, rest = len(match["indent"]), match["key"], match["rest"]
            if table is not None and indent <= table.indent:
                self.flush(table)
                table = None
            while stack and stack[-1][0] >= indent:
                stack.pop()
            parent = tuple(entry[1] for entry in stack)
            path = (*parent, key)
            if table is None and (kind := table_kind(path)) is not None:
                head = f"{match['indent']}{'config' if key == 'env' else key}:{rest}"
                self.out.append(head)
                table = Table(indent, kind, path, len(self.out), indent + 2)
                stack.append((indent, key))
                continue
            kind = table_kind(parent)
            if table is not None and kind is not None and parent == table.path:
                table.entry_indent = indent
                value_text, comment = split_comment(rest)
                try:
                    value = yaml.safe_load(value_text) if value_text else None
                except yaml.YAMLError as exc:
                    self.fail(number, f"{key}: {exc}")
                    value = None
                if value_text.startswith(("[", "{")) and not value_text.endswith(("]", "}")):
                    self.fail(number, f"{key}: a value over several lines is not converted")
                body = self.entry(table, number, key, value)
                if body is not None:
                    self.out.append(f"{match['indent']}{body}{comment}")
                    table.end = len(self.out)
                elif comment:
                    self.out.append(f"{match['indent']}{comment.strip()}")
                    table.end = len(self.out)
                continue
            self.out.append(raw)
            stack.append((indent, key))
        if table is not None:
            self.flush(table)
        return "\n".join(self.out) + "\n"


def convert(text: str, source: str) -> str:
    """Site file ``text`` in the config form.

    :raises MigrateError: every name that is no config key, with its line.
    """
    converter = Converter(text, source)
    result = converter.run()
    if converter.errors:
        raise MigrateError("\n".join(converter.errors))
    return result


def validate(text: str, source: str) -> site_schema.Site:
    """Site file ``text`` validated as a site file.

    :raises MigrateError: the first refusals, naming the file and the field.
    """
    try:
        raw: Any = yaml.load(text, Loader=yaml_file.UniqueKeyLoader)  # noqa: S506  # a SafeLoader subclass
        return site_schema.Site.model_validate(raw)
    except (yaml.YAMLError, pydantic.ValidationError) as exc:
        if isinstance(exc, pydantic.ValidationError):
            problems = "\n  ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
            )
            raise MigrateError(f"{source}:\n  {problems}") from exc
        raise MigrateError(f"{source}: {exc}") from exc


def migrate(old: pathlib.Path, new: pathlib.Path) -> None:
    """Convert ``old`` into ``new`` and validate the result; ``new`` is written (for inspection) even when it is invalid.

    :raises MigrateError: a name to settle by hand, or a result that is no valid site file.
    """
    text = convert(old.read_text(encoding="utf-8"), str(old))
    new.write_text(text, encoding="utf-8")
    validate(text, str(new))


def main(argv: list[str] | None = None) -> int:
    """``hpcagent-bench experiment migrate-site OLD NEW``."""
    parser = argparse.ArgumentParser(prog="hpcagent-bench experiment migrate-site", description=__doc__)
    parser.add_argument("old", type=pathlib.Path, help="the site experiments.yaml in the env form")
    parser.add_argument("new", type=pathlib.Path, help="where the config form is written; refused when it exists")
    args = parser.parse_args(argv)
    if args.new.exists():
        print(f"migrate-site: {args.new} exists; refusing to overwrite it", file=sys.stderr)
        return 2
    try:
        migrate(args.old, args.new)
    except MigrateError as exc:
        print(f"migrate-site: {exc}", file=sys.stderr)
        return 2
    print(f"{args.new}: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

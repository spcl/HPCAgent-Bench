# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot converter of a site ``experiments.yaml`` from the env form to the config form.

    hpcagent-bench experiment migrate-site OLD NEW

The old form named settings by launch variable (``env:`` maps of ``INFERENCE_MODE: replicas``); the new one names
``config.yaml`` keys (``config:`` maps of ``inference.mode: replicas``). Every line of an env table is rewritten in
place, comments and blank lines kept: a name becomes its dotted key (:data:`hpcagent_bench.cluster.site_schema.SHELL_NAMES`, ``OLD_NAMES``,
or ``HPCAGENT_BENCH_<KEY>`` read as ``<key>``), a value is read as the launch file spelled it and written as the key's
type (``[low, medium]`` as ``"low medium"``, ``"[1,2,4]"`` as ``[1, 2, 4]``), the third-party engine variables
(``SGLANG_*``, ``AITER_*``, ``NCCL_*``, ``VLLM_*``) gather under ``inference.engine_env``, and ``HPCAGENT_BENCH_SYSTEM`` of a
hardware becomes its ``system``. An entry the converter cannot place is refused with its line and name: a name that is
none of these, a value that is empty or not on its key's line, and a setting of one engine that a setup of the other
would inherit under the key both share (:meth:`Converter.check_engines`). NEW is written only once the result is a valid
site file."""

import argparse
import dataclasses
import json
import os
import pathlib
import re
import sys
from collections.abc import Iterator, Mapping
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
#: The keys two engines share, under each engine's old name: name -> (dotted key, engine).
SHARED_NAMES: dict[str, tuple[str, str]] = {
    name: (dotted, engine)
    for dotted, engines in site_schema.ENGINE_NAMES.items()
    if len(engines) > 1
    for engine, name in engines.items()
}
#: The generic serving layers a site's models extend.
PROTOCOL_SPEC = pathlib.Path(__file__).with_name("protocol.yaml")

type Path = tuple[str, ...]


class MigrateError(ValueError):
    """A site file the converter cannot convert or whose result is no valid site file."""


def inverse_names() -> dict[str, str]:
    """Old env name -> the dotted key it stands for."""
    names = {legacy: dotted for dotted, legacy in (site_schema.SHELL_NAMES | site_schema.OLD_NAMES).items()}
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
        plain = PLAIN.match(value) and yaml.safe_load(f"[{value}]") == [value]
        return value if plain else json.dumps(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return json.dumps(value)


def subtable(document: object, path: Path) -> dict[str, object]:
    """The mapping of ``document`` at key ``path``, empty where there is none."""
    for key in path:
        document = document.get(key) if isinstance(document, dict) else None
    return document if isinstance(document, dict) else {}


def key_nodes(node: yaml.Node | None, path: Path = ()) -> Iterator[tuple[Path, yaml.Node, yaml.Node]]:
    """``(key path, key, value)`` of every mapping entry below ``node``, outer entries first."""
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            yield (*path, str(key.value)), key, value
            if key.tag != yaml_file.MERGE_TAG:
                yield from key_nodes(value, (*path, str(key.value)))
                continue
            for merged in value.value if isinstance(value, yaml.SequenceNode) else [value]:
                yield from key_nodes(merged, path)


@dataclasses.dataclass(slots=True)
class Table:
    """An env table being rewritten: where it ends and what it collects."""

    indent: int
    kind: str
    path: tuple[str, ...]
    #: Output index of the table's own line, and after its last entry.
    head: int
    end: int
    #: Whether an entry left the table (a ``system``), and whether the converted table holds one.
    emptied: bool = False
    filled: bool = False
    entry_indent: int = 0
    seen: dict[str, str] = dataclasses.field(default_factory=dict)
    engine_env: dict[str, str] = dataclasses.field(default_factory=dict)
    system: str | None = None
    #: The system entry's site facts a table spells (line number, field, text): they belong to ``systems.yaml``.
    facts: list[tuple[int, str, str]] = dataclasses.field(default_factory=list)


class Converter:
    """Rewrites one site file's text."""

    def __init__(self, text: str, source: str) -> None:
        """:raises MigrateError: ``text`` is no YAML."""
        self.lines = text.splitlines()
        self.source = source
        self.names = inverse_names()
        self.out: list[str] = []
        self.errors: list[str] = []
        self.protocol = yaml_file.load(PROTOCOL_SPEC, pydantic.TypeAdapter(site_schema.Protocol)).layer
        try:
            self.document: Any = yaml.load(text, Loader=yaml_file.UniqueKeyLoader)  # noqa: S506  # a SafeLoader subclass
            nodes = list(key_nodes(yaml.compose(text, Loader=yaml.SafeLoader)))
        except yaml.YAMLError as exc:
            raise MigrateError(f"{source}: {exc}") from exc
        #: Key path -> the line that spells it, and that line -> the value node of its first key.
        self.line_of: dict[Path, int] = {path: key.start_mark.line + 1 for path, key, unused in nodes}
        self.value_at: dict[int, yaml.Node] = {}
        for unused, key, value in nodes:
            self.value_at.setdefault(key.start_mark.line + 1, value)

    def fail(self, number: int, message: str) -> None:
        self.errors.append(f"{self.source}:{number}: {message}")

    def entry(self, table: Table, number: int, name: str, value: object) -> str | None:
        """The converted line body (``dotted: value``) for old entry ``name``, None when it was collected or refused."""
        where = ".".join(table.path)
        if name in site_schema.LIMIT_OVERRIDE_KEYS:
            self.fail(number, f"{name}: limits are fixed per experiment, never per episode or retry")
            return None
        if name == "HPCAGENT_BENCH_SYSTEM" and table.kind == "env" and table.path[0] == "hardware":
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

    def value(self, number: int, raw: str, key: str) -> tuple[object, str]:
        """The value of the entry on line ``number`` and what follows it there (a comment with its leading spaces).

        :raises MigrateError: no value, a mapping, or a value that does not stand whole on the line."""
        node = self.value_at[number]
        if isinstance(node, yaml.ScalarNode) and node.tag == "tag:yaml.org,2002:null":
            raise MigrateError(f"{key}: no value")
        if isinstance(node, yaml.MappingNode):
            raise MigrateError(f"{key}: a mapping is no launch value")
        start, end = node.start_mark, node.end_mark
        if (start.line + 1, end.line + 1) != (number, number):
            raise MigrateError(f"{key}: a value over several lines or an alias is not converted: write it on this line")
        return yaml.safe_load(raw[start.column : end.column]), raw[end.column :].rstrip()

    def check_head(self, number: int, key: str) -> None:
        """Refuse an env table with no entry, or with its entries on its own line."""
        node = self.value_at[number]
        if isinstance(node, yaml.ScalarNode) and node.tag == "tag:yaml.org,2002:null":
            self.fail(number, f"{key}: an empty table: delete it")
        elif isinstance(node, yaml.MappingNode) and node.flow_style and node.value:
            self.fail(number, f"{key}: a {{...}} table is not converted: write one entry per line")

    def lineage(self, kind: str, name: str, seen: tuple[str, ...] = ()) -> list[str]:
        """``name`` and what it ``extends`` in the ``kind`` table of the site or the protocol's layers, parents first."""
        parents = subtable(self.document, (kind, name)).get("extends") or []
        if kind == "layer" and name in self.protocol:
            parents = list(self.protocol[name].extends)
        names: list[str] = []
        for parent in [parents] if isinstance(parents, str) else parents if isinstance(parents, list) else []:
            if parent not in (*seen, name):
                names += [
                    each
                    for each in self.lineage("layer" if kind == "model" else kind, parent, (*seen, name))
                    if each not in names
                ]
        return [*names, name]

    def setups(self) -> Iterator[tuple[str, list[Path]]]:
        """Every setup the site renders: its name and the paths of its env tables, lowest first."""
        for model in subtable(self.document, ("model",)):
            layers: list[Path] = [("layer", name, "env") for name in self.lineage("model", model)[:-1]]
            tops: list[tuple[str, list[Path]]] = [("", [])]
            for name in subtable(self.document, ("hardware",)):
                if model in subtable(self.document, ("hardware", name, "models")):
                    tops.append((f" on {name}", [("hardware", name, "env"), ("hardware", name, "models", model)]))
            for name, bench in subtable(self.document, ("bench",)).items():
                if isinstance(bench, dict) and bench.get("model") == model:
                    tops.append((f" as bench {name}", [("bench", name, "env")]))
            for experiment in subtable(self.document, ("experiment",)) or [""]:
                chain = self.lineage("experiment", experiment) if experiment else []
                tables: list[Path] = [
                    ("site",),
                    *(("experiment", name, "env") for name in chain),
                    *layers,
                    ("model", model, "env"),
                    *(("experiment", name, "models", model) for name in chain),
                ]
                for suffix, top in tops:
                    yield f"{experiment}:{model}{suffix}".removeprefix(":"), [*tables, *top]

    def check_engines(self) -> None:
        """Refuse a setting of one engine (``VLLM_EXTRA_ARGS``) that would reach a setup the other engine serves: the
        old launch ignored it there, and the key both engines share (``inference.extra_args``) would apply it."""
        refused: set[Path] = set()
        for setup, tables in self.setups():
            settings: dict[str, object] = {}
            #: Shared key -> its entries, lowest first: where, for which engine ("" for both) and its text.
            shared: dict[str, list[tuple[Path, str, str]]] = {}
            for table in tables:
                entries: Mapping[str, object] = subtable(self.document, table)
                if table[0] == "layer" and table[1] in self.protocol:
                    entries = {config.env_name(key): value for key, value in self.protocol[table[1]].config.items()}
                for name, value in entries.items():
                    dotted, engine = SHARED_NAMES.get(name) or (self.names.get(name, ""), "")
                    settings[dotted] = value
                    shared.setdefault(dotted, []).append(((*table, name), engine, old_text(value)))
            if settings.get("inference.source", "node") != "node":
                continue
            serving = str(settings.get("inference.engine") or config.default_value("inference.engine"))
            for dotted in sorted({key for key, unused in SHARED_NAMES.values()} & set(shared)):
                path, engine, text = shared[dotted][-1]
                before = [entry[2] for entry in shared[dotted] if entry[1] in ("", serving)]
                if engine in ("", serving) or before[-1:] == [text] or path in refused:
                    continue
                refused.add(path)
                self.fail(
                    self.line_of[path],
                    f"{path[-1]}: {engine}'s alone, and as {dotted} it would reach {setup}, which {serving} serves: "
                    f"move it to the models {engine} serves, or name {dotted} for that setup",
                )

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
            table.filled = True
            extra.append(f"{pad}inference.engine_env:")
            extra += [f"{pad}  {name}: {json.dumps(text)}" for name, text in table.engine_env.items()]
        if table.system is not None:
            # a hardware's `system:` is a field of the hardware, one level above its env table
            extra.append(f"{' ' * table.indent}system: {inline(table.system)}")
        self.out[table.end : table.end] = extra
        if table.emptied and not table.filled:
            self.out[table.head] = re.sub(r"^( *[^:]+:(?: *&\S+)?)", r"\1 {}", self.out[table.head])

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
                self.check_head(number, key)
                self.out.append(head)
                table = Table(indent, kind, path, len(self.out) - 1, len(self.out), entry_indent=indent + 2)
                stack.append((indent, key))
                continue
            kind = table_kind(parent)
            if table is not None and kind is not None and parent == table.path:
                table.entry_indent = indent
                if number not in self.value_at:  # a further line of a value refused above
                    continue
                try:
                    value, comment = self.value(number, raw, key)
                except MigrateError as exc:
                    self.fail(number, str(exc))
                    continue
                body = self.entry(table, number, key, value)
                if body is not None:
                    table.filled = True
                    self.out.append(f"{match['indent']}{body}{comment}")
                    table.end = len(self.out)
                else:
                    table.emptied = True
                if body is None and comment:
                    self.out.append(f"{match['indent']}{comment.strip()}")
                    table.end = len(self.out)
                continue
            self.out.append(raw)
            stack.append((indent, key))
        if table is not None:
            self.flush(table)
        self.check_engines()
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
    """Convert ``old``, validate the result and write it to ``new``; nothing is written when either refuses.

    :raises MigrateError: a name to settle by hand, or a result that is no valid site file.
    """
    text = convert(old.read_text(encoding="utf-8"), str(old))
    validate(text, f"{old}, converted")
    new.write_text(text, encoding="utf-8")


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

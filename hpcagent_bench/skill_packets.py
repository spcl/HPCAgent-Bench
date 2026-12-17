# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one packet format: a ``packets.<key>`` table (:class:`PacketTable`), shipped in :data:`SHIPPED` and declared by
a plugin in its ``plugin.yaml``. The shipped tables register here in file order (each packet's slot); a plugin's after
them (:mod:`hpcagent_bench.plugins`). A recorded key's definition is immutable: a changed meaning is a NEW key."""

import pathlib
from collections.abc import Collection, Mapping
from typing import Any

import pydantic
from hpcagent_agent import yaml_file

from hpcagent_bench import paths
from hpcagent_bench.vocabulary import PACKETS, PacketDef, PacketDevice, PacketPhase

__all__ = [
    "MOVED_PACKET_SLOTS",
    "SHIPPED",
    "SHIPPED_TABLES",
    "PacketTable",
    "definition",
    "merged_table",
    "register_shipped",
    "shipped_pages",
]

#: Slots of the CPF ablation arms now declared by the papers/cpf workspace plugin. Kept empty so every packet
#: registered after one (including the frozen `cpf-gpu-bare`) keeps the colour it drew in published figures.
MOVED_PACKET_SLOTS: frozenset[int] = frozenset({27, 32, 34, 35, 37})

#: The shipped packets' tables.
SHIPPED = paths.PACKAGE / "packets.yaml"
#: The one model of the shipped packets file: packet key -> its table (:class:`PacketTable` once merged with what it extends).
PACKETS_FILE = pydantic.TypeAdapter(dict[str, dict[str, Any]])
#: The shipped tables as declared, so a plugin's ``extends`` can resolve outside its own manifest.
SHIPPED_TABLES: dict[str, dict[str, Any]] = {}


class PacketTable(pydantic.BaseModel):
    """One ``packets.<key>`` table (``docs/extending/packets.md``). ``skills`` default to the page named like the key
    when its source ships one; ``overlays`` are prompt overlay references (``docs/prompts.md``); ``extends`` names a
    table of the same file whose fields this one starts from; ``agent`` names the plugin phases the agent runs;
    ``harness`` the harness its setups run on (none: any)."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    name: str = pydantic.Field(min_length=1)
    aliases: tuple[str, ...] = ()
    extends: str = ""
    skills: tuple[str, ...] = ()
    packets: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    mcp: tuple[str, ...] = ()
    agents: tuple[str, ...] = ()
    env: dict[str, str] = pydantic.Field(default_factory=dict[str, str])
    overlays: tuple[str, ...] = ()
    agent: tuple[str, ...] = ()
    device: PacketDevice | None = None
    frozen: str = ""
    marker: str = ""
    short: str = ""
    harness: str = ""


def merged_table(
    tables: Mapping[str, Mapping[str, Any]],
    key: str,
    where: str,
    chain: tuple[str, ...] = (),
    bases: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Table ``key`` of ``tables`` with the fields of the one it ``extends`` under it: tables merge key by key, any
    other value replaces; ``aliases`` are never inherited, being names of one packet. ``tables`` (the source's own)
    wins over ``bases`` (shipped packets and earlier plugins' tables), so an arm extends a base it did not declare.

    :raises ValueError: ``extends`` names no table of either source, or the chain loops.
    """
    raw = dict(tables[key])
    base = raw.get("extends", "")
    if not base:
        return raw
    available: Mapping[str, Mapping[str, Any]] = {**(bases or {}), **tables}
    if not isinstance(base, str) or base not in available:
        raise ValueError(
            f"{where}: packet {key!r} extends {base!r}, which no table declares; valid: {sorted(available)}"
        )
    if base in (*chain, key):
        raise ValueError(f"{where}: packet {key!r} extends itself through {[*chain, key, base]}")
    merged = merged_table(available, base, where, (*chain, key))
    merged.pop("aliases", None)
    return deep_merged(merged, raw)


def deep_merged(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """``over`` on top of ``base``: tables merge key by key, any other value (a list, a string) replaces."""
    out = dict(base)
    for key, value in over.items():
        inherited = out.get(key)
        out[key] = deep_merged(inherited, value) if isinstance(value, dict) and isinstance(inherited, dict) else value
    return out


def validated(
    tables: Mapping[str, Mapping[str, Any]],
    where: str,
    bases: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, PacketTable]:
    """Every table of ``tables``, merged with what it extends and validated, in file order; ``bases`` are the tables
    of other sources this one may extend (shipped packets, then earlier plugins in registration order)."""
    out: dict[str, PacketTable] = {}
    for key in tables:
        try:
            out[key] = PacketTable.model_validate(merged_table(tables, key, where, bases=bases))
        except pydantic.ValidationError as exc:
            raise ValueError(f"{where}: packet {key!r}: {exc}") from exc
    return out


def definition(
    key: str,
    table: PacketTable,
    pages: Collection[str],
    *,
    tools: tuple[str, ...] | None = None,
    phases: tuple[PacketPhase, ...] = (),
    workflow: str = "",
    route: str = "",
) -> PacketDef:
    """The packet ``key``'s table declares; ``pages`` are the pages its source ships (the default ``skills``), and
    ``tools``, ``phases`` and ``workflow`` what a plugin's phases derive (``tools`` None: the table's own); ``route``
    the judge route of a plugin packet's tools."""
    skills = table.skills or ((key,) if key in pages else ())
    return PacketDef(
        name=table.name,
        skills=skills,
        packets=table.packets,
        env=tuple(table.env.items()),
        prompt_overlays=table.overlays,
        tools=table.tools if tools is None else tools,
        mcp=table.mcp,
        agents=table.agents,
        device=table.device,
        frozen=table.frozen,
        marker=table.marker,
        short=table.short,
        phases=phases,
        workflow=workflow,
        route=route,
        harness=table.harness,
    )


def shipped_pages() -> frozenset[str]:
    """The shipped skill pages, by directory name."""
    return frozenset(page.parent.name for page in (paths.PACKAGE / "skills").glob("*/SKILL.md"))


def register_shipped(path: pathlib.Path = SHIPPED) -> tuple[str, ...]:
    """Register the no-packet control, then every table of ``path`` in file order; the keys registered."""
    tables = yaml_file.load(path, PACKETS_FILE)
    checked = validated(tables, str(path))
    if phased := sorted(key for key, table in checked.items() if table.agent):
        raise ValueError(f"{path}: packets {phased} name agent phases, which only a plugin declares")
    SHIPPED_TABLES.update(tables)
    pages = shipped_pages()
    PACKETS.retired = MOVED_PACKET_SLOTS
    PACKETS.add("", PacketDef(name="No Skill Packet"), slotted=False)
    for key, table in checked.items():
        PACKETS.add(key, definition(key, table, pages), aliases=table.aliases)
    return tuple(checked)


#: Register the shipped packet keys on import.
register_shipped()

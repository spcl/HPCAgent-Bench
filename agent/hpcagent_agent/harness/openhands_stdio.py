# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The OpenHands runner's stdio MCP client factory: one handle per ``mcpServers`` entry, and as a program
(``python -m hpcagent_agent.harness.openhands_stdio MCP_JSON NAME``) the start of one server.

The SDK saves the configuration of its servers with the conversation, which an episode archive holds. So it is given
:func:`by_name`: the file and the name of each entry, and no credential. The program reads the entry's own environment,
the episode's judge token in it, from the file, which no archive holds.

``mcp`` imports stay inside functions: the package exists only in the OpenHands venv
(``agent/harness/openhands``, mcp 1.x, while this package pins mcp >= 2.3 for the server), so an interpreter
without it must still import this module and collect tests that build a handle."""

import os
import pathlib
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, NoReturn, cast

from hpcagent_agent import judge_key
from hpcagent_agent.records import McpConfig

__all__ = ["SERVER_KEYS", "StdioClient", "by_name", "main", "server_parameters"]

#: The entry keys a stdio launch takes; a Claude-format config entry may carry transport keys a stdio
#: client must not see (``url`` and friends), and :func:`server_parameters` drops them.
SERVER_KEYS = ("command", "args", "env", "cwd")


def by_name(config: pathlib.Path, environ: Mapping[str, str], cwd: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Each server of the ``mcp.json`` ``config`` as the launch of this program, in ``cwd`` and under ``environ`` without
    its credentials (:func:`judge_key.holds_credential`)."""
    env = {name: value for name, value in environ.items() if not judge_key.holds_credential(name)}
    return {
        name: {
            "command": sys.executable,
            "args": ["-m", "hpcagent_agent.harness.openhands_stdio", str(config), name],
            "env": env,
            "cwd": str(cwd),
        }
        for name in McpConfig.model_validate_json(config.read_bytes()).mcpServers
    }


def server_parameters(server: Mapping[str, Any]) -> Any:  # noqa: ANN401
    """One ``mcpServers`` entry as the stdio launch parameters: the interpreter to run the server on and
    its argv (the driver's mcp.json names the driver's own interpreter and server module)."""
    from mcp import StdioServerParameters

    return StdioServerParameters(**{key: server[key] for key in SERVER_KEYS if key in server})


class StdioClient:
    """A stdio client handle for one ``mcpServers`` entry: the launch parameters at construction, the
    connection and session only inside :meth:`connect`."""

    def __init__(self, server: Mapping[str, Any]) -> None:
        self.params = server_parameters(server)

    @property
    def command(self) -> list[str]:
        """The server's launch argv: the interpreter that runs it and the module with its arguments."""
        return [str(self.params.command), *(str(argument) for argument in self.params.args or ())]

    @asynccontextmanager
    async def connect(self, read_timeout_seconds: float | timedelta | None = None) -> AsyncIterator[Any]:
        """The connected ``ClientSession`` over stdio: the transport, then the session whose per-call wait
        is ``read_timeout_seconds`` (spelled per mcp generation by ``run_openhands.read_timeout``)."""
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        async with (
            stdio_client(self.params) as (read, write),
            ClientSession(read, write, read_timeout_seconds=cast("Any", read_timeout_seconds)) as session,
        ):
            yield session


def main(argv: list[str]) -> NoReturn:
    """Become the server ``NAME`` of ``MCP_JSON``, its entry's environment over this process's."""
    config, name = argv
    server = McpConfig.model_validate_json(pathlib.Path(config).read_bytes()).mcpServers[name]
    os.execvpe(server.command, [server.command, *server.args], {**os.environ, **server.env})


if __name__ == "__main__":
    main(sys.argv[1:])

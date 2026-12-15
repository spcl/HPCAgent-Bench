# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``--forked``: run each test in a forked child, so a native abort (a bad ctypes index) is one red test.

The child runs the whole test protocol and returns its reports through pytest's own
``pytest_report_to_serializable`` hook, the one pytest-xdist ships reports over, pickled so a skip's
``longrepr`` tuple stays a tuple. A child that dies before it
reports (a signal, a hard exit) becomes one failed report that names the signal or the exit status.
"""

import os
import pickle
import signal

import pytest
from _pytest.runner import runtestprotocol

EXIT_WITHOUT_REPORT = 3


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("forked").addoption(
        "--forked", action="store_true", dest="forked", default=False, help="box each test run in a forked child"
    )


def child_reports(item: pytest.Item) -> bytes:
    reports = runtestprotocol(item, log=False)
    return pickle.dumps(
        [item.config.hook.pytest_report_to_serializable(config=item.config, report=report) for report in reports]
    )


def read_all(fd: int) -> bytes:
    chunks: list[bytes] = []
    while chunk := os.read(fd, 1 << 20):
        chunks.append(chunk)
    return b"".join(chunks)


def death_message(status: int) -> str:
    if os.WIFSIGNALED(status):
        return f"running the test CRASHED with signal {signal.Signals(os.WTERMSIG(status)).name}"
    return f"running the test EXITED with status {os.WEXITSTATUS(status)}"


def forked_reports(item: pytest.Item) -> list[pytest.TestReport]:
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
        status = EXIT_WITHOUT_REPORT
        try:
            os.close(read_end)
            payload = child_reports(item)
            with os.fdopen(write_end, "wb") as pipe:
                pipe.write(payload)
            status = 0
        finally:
            os._exit(status)
    os.close(write_end)
    payload = read_all(read_end)
    os.close(read_end)
    status = os.waitpid(pid, 0)[1]
    if payload:
        return [
            item.config.hook.pytest_report_from_serializable(config=item.config, data=data)
            for data in pickle.loads(payload)
        ]
    return [
        pytest.TestReport(
            nodeid=item.nodeid,
            location=item.location,
            keywords={name: 1 for name in item.keywords},
            outcome="failed",
            longrepr=f"{item.nodeid}: {death_message(status)}",
            when="call",
        )
    ]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> bool | None:
    if not item.config.getoption("forked"):
        return None
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    for report in forked_reports(item):
        item.ihook.pytest_runtest_logreport(report=report)
    item.session._setupstate.teardown_exact(nextitem)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True

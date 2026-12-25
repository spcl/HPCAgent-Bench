# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch.procs: exit statuses as bash reports them and the bounded wait."""

from hpcagent_bench.launch import procs


def test_a_signal_death_reports_128_plus_n() -> None:
    assert [procs.exit_status(code) for code in (0, 3, -15)] == [0, 3, 143]


def test_wait_until_tells_ready_dead_and_timeout() -> None:
    assert procs.wait_until(lambda: True, 1, 0.01, lambda: True) == procs.Ready.READY
    assert procs.wait_until(lambda: False, 1, 0.01, lambda: False) == procs.Ready.DEAD
    assert procs.wait_until(lambda: False, 0.05, 0.01, lambda: True) == procs.Ready.TIMEOUT

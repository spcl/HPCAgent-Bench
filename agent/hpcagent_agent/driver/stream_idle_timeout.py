# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``$CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS``, resolved here and nowhere else (stdlib only): a full-context prefill at
the worst-case per-request throughput, times a margin, clamped into what the CLI honours. ``node.py`` sets it."""

__all__ = [
    "CEILING_MS",
    "FLOOR_MS",
    "MEASURED_NODE_PROMPT_TOK_S",
    "SAFETY_MARGIN",
    "clamp_ms",
    "derive_ms",
]

#: The CLI's own hard clamp on this setting, read off the installed binary.
FLOOR_MS = 10_000
CEILING_MS = 1_800_000

#: Node-aggregate prompt throughput (tokens/s) measured on one MI300A node under full contention; divided by the
#: setup's agent.workers for one request's share.
MEASURED_NODE_PROMPT_TOK_S = 1594.39

#: Margin over the worst-case mean (the throughput above is an average, not a floor).
SAFETY_MARGIN = 3.0


def clamp_ms(requested_ms: float) -> int:
    """``requested_ms`` inside the CLI's own bounds -- what it would clamp it to anyway."""
    return int(min(max(requested_ms, FLOOR_MS), CEILING_MS))


def derive_ms(
    context_tokens: int,
    agents_per_node: int,
    node_tok_s: float = MEASURED_NODE_PROMPT_TOK_S,
    margin: float = SAFETY_MARGIN,
) -> int:
    """The idle timeout covering a full-context prefill at worst-case concurrency; :data:`CEILING_MS` when either
    input is <= 0."""
    if context_tokens <= 0 or agents_per_node <= 0:
        return CEILING_MS
    per_request_tok_s = node_tok_s / agents_per_node
    return clamp_ms(context_tokens / per_request_tok_s * margin * 1000)

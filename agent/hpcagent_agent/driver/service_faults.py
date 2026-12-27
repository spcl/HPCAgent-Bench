# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which ends of a claude-code run its model service caused, read from the source of the pinned CLI, 2.1.303.

The CLI closes a run it gave up on as a ``result`` of subtype ``success`` with ``is_error``. That event carries the HTTP
status of the failed request (``api_error_status``, none for a lost connection), and the ``assistant`` event before it, which
stands for the reply, the class of the error (``error``). The two name every fault. The printed text decides only where
both are silent, as in transcripts of an older CLI."""

import enum

from hpcagent_agent.stream_models import ClaudeEvent

__all__ = ["FAULT_CLASSES", "FAULT_STATUS", "FAULT_TEXTS", "ServiceFault", "service_fault"]


class ServiceFault(enum.Enum):
    """What the service did to the request that ended a run."""

    #: It failed, or did not answer.
    LOST = enum.auto()
    #: It took no more requests just then.
    THROTTLED = enum.auto()
    #: It refused the key: unknown, out of credit or without access.
    REFUSED = enum.auto()


#: By HTTP status; every status from 500 on is :attr:`ServiceFault.LOST`. The agent cannot cause a 404: the driver names
#: the model and the address. A 400 or 413 answers what the agent's session holds, so it is the agent's.
FAULT_STATUS = {
    401: ServiceFault.REFUSED,
    402: ServiceFault.REFUSED,
    403: ServiceFault.REFUSED,
    404: ServiceFault.LOST,
    408: ServiceFault.LOST,
    409: ServiceFault.LOST,
    429: ServiceFault.THROTTLED,
}

#: By the CLI's class of the error. Its other classes are the agent's (``invalid_request``, ``max_output_tokens``) or say
#: nothing (``unknown``). A lost connection, a timeout and a reply that broke off are all ``server_error``.
FAULT_CLASSES = {
    "server_error": ServiceFault.LOST,
    "overloaded": ServiceFault.LOST,
    "model_not_found": ServiceFault.LOST,
    "rate_limit": ServiceFault.THROTTLED,
    "authentication_failed": ServiceFault.REFUSED,
    "billing_error": ServiceFault.REFUSED,
    "account_on_hold": ServiceFault.REFUSED,
    "verification_required": ServiceFault.REFUSED,
    "oauth_org_not_allowed": ServiceFault.REFUSED,
}

#: By what the CLI prints, lower-case. The first that matches counts.
FAULT_TEXTS = (
    ("api error: 401", ServiceFault.REFUSED),
    ("api error: 402", ServiceFault.REFUSED),
    ("api error: 403", ServiceFault.REFUSED),
    ("invalid api key", ServiceFault.REFUSED),
    ("credit balance is too low", ServiceFault.REFUSED),
    ("api error: 429", ServiceFault.THROTTLED),
    ("request rejected (429)", ServiceFault.THROTTLED),
    ("temporarily limiting requests", ServiceFault.THROTTLED),
    ("rate limit", ServiceFault.THROTTLED),
    ("api error: 5", ServiceFault.LOST),
    ("repeated 529 overloaded errors", ServiceFault.LOST),
    # No connection, or one that broke before the reply.
    ("connection refused — a firewall or proxy may be blocking it", ServiceFault.LOST),
    ("connection dropped (", ServiceFault.LOST),
    ("can't reach the api server", ServiceFault.LOST),
    ("no internet route", ServiceFault.LOST),
    ("couldn't connect through your proxy", ServiceFault.LOST),
    ("unable to connect to api", ServiceFault.LOST),
    ("connection to the api was lost", ServiceFault.LOST),
    ("connection error", ServiceFault.LOST),
    ("request timed out", ServiceFault.LOST),
    ("operation timed out", ServiceFault.LOST),
    ("no response from api", ServiceFault.LOST),
    # A reply that broke off.
    ("connection lost", ServiceFault.LOST),
    ("connection closed before the response finished", ServiceFault.LOST),
    ("connection closed mid-response", ServiceFault.LOST),
    ("server error mid-response", ServiceFault.LOST),
    ("the response stalled before a response was produced", ServiceFault.LOST),
    ("stalled mid-stream", ServiceFault.LOST),
    ("the response stopped arriving", ServiceFault.LOST),
    ("part of the response never arrived", ServiceFault.LOST),
    ("the response stream was malformed", ServiceFault.LOST),
)


def service_fault(closing: ClaudeEvent, named: str) -> ServiceFault | None:
    """The service's part in the end of a run with its ``closing`` event, whose last reply is an error of class ``named``
    ("" when it is a reply); None when the run ended by itself or on an error of the agent's."""
    if not closing.is_error:
        return None
    status = closing.api_error_status
    if status in FAULT_STATUS:
        return FAULT_STATUS[status]
    if status is not None and status >= 500:
        return ServiceFault.LOST
    if named in FAULT_CLASSES:
        return FAULT_CLASSES[named]
    if status is not None or named not in ("", "unknown"):
        return None
    text = (closing.result or "").lower()
    return next((fault for mark, fault in FAULT_TEXTS if mark in text), None)

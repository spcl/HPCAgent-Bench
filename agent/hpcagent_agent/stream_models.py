# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The third-party records the agent side and the results readers take apart: Claude Code's stream-json events, the
mini-SWE-agent trajectory, a LiteLLM chat-completions response and the OpenHands events and state. Each model declares
only the fields something reads and ignores the rest, so a field a newer CLI adds changes nothing. A wrong type in a
declared field is a validation error: the caller decides whether that line is skipped. Counts are lenient: a field
that is no number reads as absent. Pydantic only."""

from collections.abc import Iterable, Mapping
from typing import Annotated

import pydantic

__all__ = [
    "INPUT_FIELDS",
    "Block",
    "ChatMessage",
    "ChatResponse",
    "ClaudeEvent",
    "CompactMetadata",
    "McpStatus",
    "Message",
    "MiniSweExtra",
    "MiniSweMessage",
    "MiniSweTrajectory",
    "ModelUsage",
    "OpenHandsEvent",
    "OpenHandsMessage",
    "OpenHandsObservation",
    "OpenHandsState",
    "StreamBody",
    "TextPart",
    "Tokens",
    "ToolFunction",
    "Usage",
    "as_claude_events",
    "claude_event",
]


def tokens_or_none(raw: object) -> object:
    """A JSON number, or a string of digits, as a whole count; None for anything else (booleans included)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int | float):
        return int(raw)
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


#: A count a record may omit or garble: None reads as "the record carries none of it".
Tokens = Annotated[int | None, pydantic.BeforeValidator(tokens_or_none)]

#: The ``usage`` fields that make up one request's prompt.
INPUT_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


class Usage(pydantic.BaseModel):
    """A ``usage`` block of Claude Code (the Anthropic Messages API's)."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    input_tokens: Tokens = None
    cache_creation_input_tokens: Tokens = None
    cache_read_input_tokens: Tokens = None
    output_tokens: Tokens = None

    def prompt(self) -> int:
        """The request's prompt: every input field."""
        return (self.input_tokens or 0) + (self.cache_creation_input_tokens or 0) + (self.cache_read_input_tokens or 0)

    def total(self) -> int | None:
        """The turn's billed tokens (input fields plus output); None when the block carries none of them."""
        present = [
            value
            for value in (
                self.input_tokens,
                self.cache_creation_input_tokens,
                self.cache_read_input_tokens,
                self.output_tokens,
            )
            if value is not None
        ]
        return sum(present) if present else None

    def reported(self) -> bool:
        """Whether the block reports any field."""
        return bool(self.model_fields_set)

    def with_input_of(self, other: "Usage") -> "Usage":
        """This block with ``other``'s input fields where ``other`` reports them."""
        return self.model_copy(update=other.model_dump(include=set(INPUT_FIELDS), exclude_none=True))

    def fuller(self, other: "Usage") -> "Usage":
        """This block, or with ``other``'s input fields when ``other`` reports the larger prompt: a request's prompt
        may arrive only in its closing ``message_delta`` (vLLM through LiteLLM reports 0 in the ``message_start``)."""
        return self if other.prompt() <= self.prompt() else self.with_input_of(other)


class ModelUsage(pydantic.BaseModel):
    """One model's entry of a ``result`` event's ``modelUsage`` (claude-code's session-cumulative tally)."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    inputTokens: Tokens = None  # noqa: N815 -- the CLI's spelling
    cacheCreationInputTokens: Tokens = None  # noqa: N815
    cacheReadInputTokens: Tokens = None  # noqa: N815
    outputTokens: Tokens = None  # noqa: N815


class Message(pydantic.BaseModel):
    """The ``message`` of an ``assistant`` or ``user`` event, or of a ``message_start``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    id: str | None = None
    model: str | None = None
    usage: Usage | None = None
    #: A prompt's text, or the content blocks (:class:`Block` reads one).
    content: str | list[dict[str, pydantic.JsonValue]] | None = None

    def ids(self, kind: str, key: str) -> set[str]:
        """The ids that the blocks of type ``kind`` hold under ``key``: of tool calls, or of the calls results answer."""
        blocks = self.content if isinstance(self.content, list) else []
        return {name for block in blocks if block.get("type") == kind and isinstance(name := block.get(key), str)}


class Block(pydantic.BaseModel):
    """One content block of a message: text, thinking, a tool call or a tool result."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    type: str | None = None
    text: str | None = None
    thinking: str | None = None
    id: str | None = None
    name: str | None = None
    input: pydantic.JsonValue = None
    tool_use_id: str | None = None
    content: pydantic.JsonValue = None
    is_error: bool | None = None


class StreamBody(pydantic.BaseModel):
    """What a streamed event carries: the raw Anthropic event, or the one inside the CLI's ``stream_event``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    type: str | None = None
    index: Tokens = None
    message: Message | None = None
    usage: Usage | None = None
    content_block: Block | None = None


class McpStatus(pydantic.BaseModel):
    """One MCP server of the ``init`` event."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    status: str | None = None


class CompactMetadata(pydantic.BaseModel):
    """What Claude Code states of a compaction in its ``compact_boundary`` event."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    #: The size of the context the compaction request read.
    pre_tokens: Tokens = None


class ClaudeEvent(StreamBody):
    """One line of a Claude Code stream-json transcript (or session file), as far as anything reads it."""

    subtype: str | None = None
    #: A ``stream_event`` carries the streamed event here.
    event: StreamBody | None = None
    api_message_id: str | None = None
    session_id: str | None = None
    uuid: str | None = None
    parent_tool_use_id: str | None = None
    timestamp: str | None = None
    mcp_servers: list[McpStatus] | None = None
    compact_metadata: CompactMetadata | None = None
    #: The driver's ``thinking_tokens`` estimate.
    estimated_tokens_delta: Tokens = None
    #: The attempt the driver's resume line starts (``driver_records.resume_marker``).
    attempt: Tokens = None
    #: The closing ``result``.
    num_turns: Tokens = None
    duration_ms: Tokens = None
    duration_api_ms: Tokens = None
    is_error: bool | None = None
    result: str | None = None
    #: The HTTP status of the request a ``result`` ended on, when that failed with one.
    api_error_status: Tokens = None
    #: The class of the error an ``assistant`` event stands for (an object in session files).
    error: pydantic.JsonValue = None
    modelUsage: dict[str, ModelUsage] | None = None  # noqa: N815 -- the CLI's spelling

    def body(self) -> StreamBody:
        """The streamed event: this one, or the one a ``stream_event`` envelope carries."""
        if self.type != "stream_event":
            return self
        return self.event or StreamBody()


def claude_event(line: str) -> ClaudeEvent | None:
    """``line`` as a Claude Code event; None for text that is no JSON object, a half-written tail, or an event whose
    declared fields have the wrong types."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        return ClaudeEvent.model_validate_json(text)
    except pydantic.ValidationError:
        return None


def as_claude_events(events: Iterable[ClaudeEvent | Mapping[str, object]]) -> list[ClaudeEvent]:
    """``events`` as :class:`ClaudeEvent`: the ones already read stand, a JSON object is validated."""
    return [event if isinstance(event, ClaudeEvent) else ClaudeEvent.model_validate(event) for event in events]


class ToolFunction(pydantic.BaseModel):
    """The ``function`` of a chat-completions tool call."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    name: str | None = None
    arguments: pydantic.JsonValue = None


class ToolCall(pydantic.BaseModel):
    """One tool call of a chat-completions assistant message."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    id: str | None = None
    function: ToolFunction | None = None


class ProviderFields(pydantic.BaseModel):
    """A message's ``provider_specific_fields``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    reasoning: pydantic.JsonValue = None


class ChatMessage(pydantic.BaseModel):
    """A chat-completions message (a LiteLLM response's, or mini-SWE-agent's history entry)."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    role: str | None = None
    content: pydantic.JsonValue = None
    reasoning_content: pydantic.JsonValue = None
    provider_specific_fields: ProviderFields | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    def reasoning(self) -> str:
        """The reasoning text the server returned, either field; empty when none."""
        found = self.reasoning_content or (
            self.provider_specific_fields.reasoning if self.provider_specific_fields else None
        )
        return found if isinstance(found, str) else ""


class Choice(pydantic.BaseModel):
    """One choice of a chat-completions response."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    message: ChatMessage | None = None


class ChatResponse(pydantic.BaseModel):
    """A LiteLLM chat-completions response, as mini-SWE-agent records it under a message's ``extra.response``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    id: str | None = None
    created: pydantic.JsonValue = None
    #: Kept as a mapping: ``runner_common.openai_usage`` reads it.
    usage: dict[str, pydantic.JsonValue] | None = None
    choices: list[Choice] | None = None


class MiniSweExtra(pydantic.BaseModel):
    """A mini-SWE-agent message's ``extra``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    response: ChatResponse | None = None
    timestamp: pydantic.JsonValue = None
    returncode: pydantic.JsonValue = None
    interrupt_type: pydantic.JsonValue = None


class MiniSweMessage(ChatMessage):
    """One message of mini-SWE-agent's ``miniswe.traj.json`` history (or of the runner's checkpoint)."""

    extra: MiniSweExtra | None = None


class MiniSweTrajectory(pydantic.BaseModel):
    """``miniswe.traj.json``: the history, each message kept as written (an unknown role is an event of the extract)."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    messages: list[dict[str, pydantic.JsonValue]] = []


class OpenHandsUsage(pydantic.BaseModel):
    """One response's token usage in OpenHands' ``base_state.json``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    response_id: str | None = None
    prompt_tokens: Tokens = None
    cache_read_tokens: Tokens = None
    completion_tokens: Tokens = None
    reasoning_tokens: Tokens = None


class OpenHandsMetrics(pydantic.BaseModel):
    """One LLM's metrics of the state."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    token_usages: list[OpenHandsUsage] = []


class OpenHandsStats(pydantic.BaseModel):
    """The state's ``stats``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    usage_to_metrics: dict[str, OpenHandsMetrics] = {}


class OpenHandsState(pydantic.BaseModel):
    """OpenHands' ``base_state.json``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    stats: OpenHandsStats = OpenHandsStats()


class TextPart(pydantic.BaseModel):
    """One part of an OpenHands content list."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    text: str | None = None


class OpenHandsMessage(pydantic.BaseModel):
    """An OpenHands ``llm_message``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    content: list[TextPart] = []
    reasoning_content: str | None = None
    thinking_blocks: list[Block] = []


class OpenHandsTool(pydantic.BaseModel):
    """One tool of a ``SystemPromptEvent``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    title: str | None = None


class OpenHandsCall(pydantic.BaseModel):
    """An ``ActionEvent``'s ``tool_call``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    arguments: pydantic.JsonValue = None


class OpenHandsObservation(pydantic.BaseModel):
    """An ``ObservationEvent``'s ``observation``."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    content: pydantic.JsonValue = None
    is_error: bool | None = None


class OpenHandsEvent(pydantic.BaseModel):
    """One OpenHands event (the runner's events log or a persisted ``events/*.json``)."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    id: str | None = None
    kind: str | None = None
    source: str | None = None
    timestamp: str | None = None
    llm_response_id: str | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    summary: str | None = None
    error: pydantic.JsonValue = None
    reasoning_content: str | None = None
    thinking_blocks: list[Block] = []
    thought: list[TextPart] = []
    llm_message: OpenHandsMessage | None = None
    system_prompt: TextPart | None = None
    tools: list[OpenHandsTool] = []
    tool_call: OpenHandsCall | None = None
    observation: OpenHandsObservation | None = None
    forgotten_event_ids: list[pydantic.JsonValue] = []

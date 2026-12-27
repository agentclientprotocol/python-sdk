from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from acp import WIRE_VALIDATION_CONTEXT
from acp import schema as v1
from acp.experimental import v2
from acp.schema import (
    AcceptElicitationResponse,
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AllowedOutcome,
    AudioContentBlock,
    AuthAccount,
    AuthStatusResponse,
    AuthStatusUpdateNotification,
    BlobResourceContents,
    CancelNotification,
    ConfigOptionUpdate,
    ContentToolCallContent,
    Cost,
    CreateFormSessionElicitationRequest,
    CumulativeUsage,
    DeniedOutcome,
    ElicitationMultiSelectPropertySchema,
    ElicitationSchema,
    EmbeddedResourceContentBlock,
    EnumOption,
    FileEditToolCallContent,
    ImageContentBlock,
    InitializeRequest,
    InitializeResponse,
    McpResultResponse,
    MessageMcpRequest,
    ModelUsage,
    NewSessionRequest,
    NewSessionResponse,
    PlanEntry,
    PromptRequest,
    QuotaMeter,
    QuotaPool,
    QuotaStatusResponse,
    QuotaStatusUpdateNotification,
    ReadTextFileRequest,
    ReadTextFileResponse,
    RequestPermissionRequest,
    RequestPermissionResponse,
    ResourceContentBlock,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfoUpdate,
    SessionNotification,
    SessionOptionsRequest,
    SessionOptionsResponse,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    SessionUpdateSubagentUpdate,
    SessionUpdateTokenUsage,
    SetSessionConfigOptionResponse,
    SetSessionConfigOptionSelectRequest,
    SetSessionTitleRequest,
    SetSessionTitleResponse,
    TerminalToolCallContent,
    TextContentBlock,
    TextResourceContents,
    TitledMultiSelectItems,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    Usage,
    UsageUpdate,
    UserMessageChunk,
    WriteTextFileRequest,
)
from acp.utils import serialize_params

GOLDEN_DIR = Path(__file__).parent / "golden"

# Map each golden fixture to the concrete schema model it should conform to.
GOLDEN_CASES: dict[str, type[BaseModel]] = {
    "auth_status_response": AuthStatusResponse,
    "auth_status_update_notification": AuthStatusUpdateNotification,
    "cancel_notification": CancelNotification,
    "content_audio": AudioContentBlock,
    "content_image": ImageContentBlock,
    "content_resource_blob": EmbeddedResourceContentBlock,
    "content_resource_link": ResourceContentBlock,
    "content_resource_text": EmbeddedResourceContentBlock,
    "content_text": TextContentBlock,
    "create_elicitation_request_titled_multiselect": CreateFormSessionElicitationRequest,
    "create_elicitation_response_accept": AcceptElicitationResponse,
    "fs_read_text_file_request": ReadTextFileRequest,
    "fs_read_text_file_response": ReadTextFileResponse,
    "fs_write_text_file_request": WriteTextFileRequest,
    "initialize_request": InitializeRequest,
    "initialize_response": InitializeResponse,
    "mcp_message_request": MessageMcpRequest,
    "mcp_message_response_result_null": McpResultResponse,
    "new_session_request": NewSessionRequest,
    "new_session_response": NewSessionResponse,
    "permission_outcome_cancelled": DeniedOutcome,
    "permission_outcome_selected": AllowedOutcome,
    "prompt_request": PromptRequest,
    "quota_status_response": QuotaStatusResponse,
    "quota_status_update_notification": QuotaStatusUpdateNotification,
    "request_permission_request": RequestPermissionRequest,
    "request_permission_response_selected": RequestPermissionResponse,
    "session_options_request": SessionOptionsRequest,
    "session_options_response": SessionOptionsResponse,
    "session_update_agent_message_chunk": AgentMessageChunk,
    "session_update_agent_thought_chunk": AgentThoughtChunk,
    "session_update_compaction_summary_chunk": SessionUpdateCompactionSummaryChunk,
    "session_update_compaction_update": SessionUpdateCompactionUpdate,
    "session_update_config_option_update": ConfigOptionUpdate,
    "session_update_plan": AgentPlanUpdate,
    "session_update_session_info_update_clear_title": SessionInfoUpdate,
    "session_update_subagent_update": SessionUpdateSubagentUpdate,
    "session_update_token_usage": SessionUpdateTokenUsage,
    "session_update_tool_call": ToolCallStart,
    "session_update_tool_call_edit": ToolCallStart,
    "session_update_tool_call_locations_rawinput": ToolCallStart,
    "session_update_tool_call_read": ToolCallStart,
    "session_update_tool_call_update_content": ToolCallProgress,
    "session_update_tool_call_update_more_fields": ToolCallProgress,
    "session_update_usage_update": UsageUpdate,
    "session_update_usage_update_clear_cumulative": UsageUpdate,
    "session_update_user_message_chunk": UserMessageChunk,
    "set_session_config_option_request": SetSessionConfigOptionSelectRequest,
    "set_session_config_option_response": SetSessionConfigOptionResponse,
    "set_session_title_request": SetSessionTitleRequest,
    "set_session_title_response": SetSessionTitleResponse,
    "tool_content_content_text": ContentToolCallContent,
    "tool_content_diff": FileEditToolCallContent,
    "tool_content_diff_no_old": FileEditToolCallContent,
    "tool_content_terminal": TerminalToolCallContent,
}

_PARAMS = tuple(sorted(GOLDEN_CASES.items()))
_PARAM_IDS = [name for name, _ in _PARAMS]

MODEL_BUILDERS: dict[str, Callable[[], BaseModel]] = {
    "content_text": lambda: TextContentBlock(text="What's the weather like today?"),
    "content_image": lambda: ImageContentBlock(
        data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB...",
        mime_type="image/png",
    ),
    "content_audio": lambda: AudioContentBlock(
        data="UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAAB...",
        mime_type="audio/wav",
    ),
    "content_resource_text": lambda: EmbeddedResourceContentBlock(
        resource=TextResourceContents(
            uri="file:///home/user/script.py",
            text="def hello():\n    print('Hello, world!')",
            mime_type="text/x-python",
        )
    ),
    "content_resource_blob": lambda: EmbeddedResourceContentBlock(
        resource=BlobResourceContents(
            uri="file:///home/user/document.pdf",
            blob="<b64>",
            mime_type="application/pdf",
        )
    ),
    "content_resource_link": lambda: ResourceContentBlock(
        name="document.pdf",
        uri="file:///home/user/document.pdf",
        mime_type="application/pdf",
        size=1_024_000,
    ),
    "tool_content_content_text": lambda: ContentToolCallContent(
        content=TextContentBlock(text="Analysis complete. Found 3 issues.")
    ),
    "tool_content_diff": lambda: FileEditToolCallContent(
        path="/home/user/project/src/config.json",
        new_text='{\n  "debug": true\n}',
        old_text='{\n  "debug": false\n}',
    ),
    "tool_content_diff_no_old": lambda: FileEditToolCallContent(
        path="/home/user/project/src/config.json",
        new_text='{\n  "debug": true\n}',
    ),
    "tool_content_terminal": lambda: TerminalToolCallContent(terminal_id="term_001"),
    "session_update_user_message_chunk": lambda: UserMessageChunk(
        content=TextContentBlock(text="What's the capital of France?")
    ),
    "session_update_agent_message_chunk": lambda: AgentMessageChunk(
        content=TextContentBlock(text="The capital of France is Paris.")
    ),
    "session_update_agent_thought_chunk": lambda: AgentThoughtChunk(
        content=TextContentBlock(text="Thinking about best approach...")
    ),
    "session_update_plan": lambda: AgentPlanUpdate(
        entries=[
            PlanEntry(
                content="Check for syntax errors",
                priority="high",
                status="pending",
            ),
            PlanEntry(
                content="Identify potential type issues",
                priority="medium",
                status="pending",
            ),
        ]
    ),
    "session_update_compaction_summary_chunk": lambda: SessionUpdateCompactionSummaryChunk(
        compaction_id="compaction_001",
        content=TextContentBlock(text="Earlier context summarized."),
    ),
    "session_update_compaction_update": lambda: SessionUpdateCompactionUpdate(
        compaction_id="compaction_001",
        status="completed",
        summary=[TextContentBlock(text="Earlier context summarized.")],
    ),
    "session_update_subagent_update": lambda: SessionUpdateSubagentUpdate(session_id="child"),
    "session_update_tool_call": lambda: ToolCallStart(
        tool_call_id="call_001",
        title="Reading configuration file",
        kind="read",
        status="pending",
    ),
    "session_update_tool_call_read": lambda: ToolCallStart(
        tool_call_id="call_001",
        title="Reading configuration file",
        kind="read",
        status="pending",
        locations=[ToolCallLocation(path="/home/user/project/src/config.json")],
        raw_input={"path": "/home/user/project/src/config.json"},
    ),
    "session_update_tool_call_edit": lambda: ToolCallStart(
        tool_call_id="call_003",
        title="Apply edit",
        kind="edit",
        status="pending",
        locations=[ToolCallLocation(path="/home/user/project/src/config.json")],
        raw_input={
            "path": "/home/user/project/src/config.json",
            "content": "print('hello')",
        },
    ),
    "session_update_tool_call_locations_rawinput": lambda: ToolCallStart(
        tool_call_id="call_lr",
        title="Tracking file",
        locations=[ToolCallLocation(path="/home/user/project/src/config.json")],
        raw_input={"path": "/home/user/project/src/config.json"},
    ),
    "session_update_tool_call_update_content": lambda: ToolCallProgress(
        tool_call_id="call_001",
        status="in_progress",
        content=[ContentToolCallContent(content=TextContentBlock(text="Found 3 configuration files..."))],
    ),
    "session_update_tool_call_update_more_fields": lambda: ToolCallProgress(
        tool_call_id="call_010",
        title="Processing changes",
        kind="edit",
        status="completed",
        locations=[ToolCallLocation(path="/home/user/project/src/config.json")],
        raw_input={"path": "/home/user/project/src/config.json"},
        raw_output={"result": "ok"},
        content=[ContentToolCallContent(content=TextContentBlock(text="Edit completed."))],
    ),
    "auth_status_response": lambda: AuthStatusResponse(
        state="authenticated",
        accounts=[AuthAccount(label="Anthropic API key", active=True, description="ANTHROPIC_API_KEY")],
    ),
    "auth_status_update_notification": lambda: AuthStatusUpdateNotification(state="unauthenticated"),
    "create_elicitation_request_titled_multiselect": lambda: CreateFormSessionElicitationRequest(
        session_id="session-1",
        mode="form",
        message="Pick areas",
        requested_schema=ElicitationSchema(
            type="object",
            properties={
                "areas": ElicitationMultiSelectPropertySchema(
                    type="array",
                    min_items=1,
                    items=TitledMultiSelectItems(
                        any_of=[
                            EnumOption(const="api", title="API", description="Server routes"),
                            EnumOption(const="ui", title="Interface"),
                        ]
                    ),
                )
            },
            required=["areas"],
        ),
    ),
    "create_elicitation_response_accept": lambda: AcceptElicitationResponse(
        action="accept",
        content={"count": 2, "ratio": 2.5, "enabled": True, "areas": ["api", "ui"]},
    ),
    "mcp_message_request": lambda: MessageMcpRequest(
        server_id="echo",
        request_id="req-1",
        method="tools/list",
        params={"cursor": "page-2"},
    ),
    "mcp_message_response_result_null": lambda: McpResultResponse(result=None),
    "quota_status_response": lambda: QuotaStatusResponse(
        pools=[
            QuotaPool(
                pool_id="plan",
                label="Pro Plan",
                url="https://example.com/usage",  # type: ignore[arg-type]
                state="available",
                meters=[
                    QuotaMeter(
                        meter_id="5h",
                        used_percent=42.5,
                        resets_at=datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc),
                        status="ok",
                    )
                ],
            )
        ]
    ),
    "quota_status_update_notification": lambda: QuotaStatusUpdateNotification(
        pools=[
            QuotaPool(
                pool_id="plan",
                state="exhausted",
                meters=[QuotaMeter(meter_id="5h", used_percent=100.0, status="exceeded")],
            )
        ]
    ),
    "session_options_request": lambda: SessionOptionsRequest(cwd="/home/user/project", session_id="sess-1"),
    "session_options_response": lambda: SessionOptionsResponse(
        config_options=[
            SessionConfigOptionSelect(
                id="speed",
                name="Speed",
                category="speed",
                type="select",
                current_value="fast",
                options=[
                    SessionConfigSelectOption(value="standard", name="Standard"),
                    SessionConfigSelectOption(value="fast", name="Fast"),
                ],
            )
        ]
    ),
    "session_update_session_info_update_clear_title": lambda: SessionInfoUpdate(
        title=None,
        updated_at="2026-12-22T07:20:01.837Z",
    ),
    "session_update_token_usage": lambda: SessionUpdateTokenUsage(
        model="claude-sonnet-4-6",
        usage=Usage(total_tokens=120),
    ),
    "session_update_usage_update": lambda: UsageUpdate(
        used=100,
        size=200000,
        cost=Cost(amount=0.02, currency="USD"),
        cumulative_usage=CumulativeUsage(
            total_tokens=250,
            input_tokens=200,
            output_tokens=50,
            models=[ModelUsage(model="claude-sonnet-4-6", usage=Usage(total_tokens=250))],
        ),
    ),
    "session_update_usage_update_clear_cumulative": lambda: UsageUpdate(
        used=0,
        size=200000,
        cumulative_usage=None,
    ),
    "set_session_title_request": lambda: SetSessionTitleRequest(session_id="sess-1", title="Refactor transport"),
    "set_session_title_response": lambda: SetSessionTitleResponse(title="Refactor transport"),
}

_MODEL_PARAMS = tuple(sorted(MODEL_BUILDERS.items()))
_MODEL_IDS = [name for name, _ in _MODEL_PARAMS]


def _load_golden(name: str) -> dict:
    path = GOLDEN_DIR / f"{name}.json"
    return json.loads(path.read_text())


def _dump_model(model: BaseModel) -> dict:
    return model.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)


def test_golden_cases_covered() -> None:
    available = {path.stem for path in GOLDEN_DIR.glob("*.json")}
    assert available == set(GOLDEN_CASES), "Add the new golden file to GOLDEN_CASES."


@pytest.mark.parametrize(
    ("name", "model_cls"),
    _PARAMS,
    ids=_PARAM_IDS,
)
def test_json_golden_roundtrip(name: str, model_cls: type[BaseModel]) -> None:
    raw = _load_golden(name)
    model = model_cls.model_validate(raw)
    assert _dump_model(model) == raw


@pytest.mark.parametrize(
    ("name", "builder"),
    _MODEL_PARAMS,
    ids=_MODEL_IDS,
)
def test_models_match_golden(name: str, builder: Callable[[], BaseModel]) -> None:
    raw = _load_golden(name)
    model = builder()
    assert isinstance(model, BaseModel)
    assert _dump_model(model) == raw


@pytest.mark.parametrize(
    "notification",
    [
        SessionNotification(session_id="parent", update=SessionUpdateSubagentUpdate(session_id="child")),
        v2.schema.UpdateSessionNotification(
            session_id="parent", update=v2.schema.SessionSubagentUpdate(session_id="child")
        ),
    ],
    ids=["v1", "v2"],
)
def test_parent_addressed_subagent_update_golden(
    notification: SessionNotification | v2.schema.UpdateSessionNotification,
) -> None:
    wire = _dump_model(notification)
    assert wire == {"sessionId": "parent", "update": _load_golden("session_update_subagent_update")}

    decoded = type(notification).model_validate(wire)
    assert decoded.session_id == "parent"
    assert type(decoded.update) is type(notification.update)
    assert isinstance(decoded.update, SessionUpdateSubagentUpdate | v2.schema.SessionSubagentUpdate)
    assert decoded.update.session_id == "child"


@pytest.mark.parametrize(
    ("base", "v2_base", "tag", "required", "clear", "array_field"),
    [
        (
            v1.SubagentUpdate,
            v2.schema.SubagentUpdate,
            "subagent_update",
            {"sessionId": "child"},
            {
                "title": None,
                "description": None,
                "capabilities": None,
                "state": None,
                "cwd": None,
                "additionalDirectories": None,
                "_meta": None,
            },
            "additionalDirectories",
        ),
        (
            v1.SessionMessage,
            v2.schema.SessionMessage,
            "session_message",
            {"messageId": "msg"},
            {
                "senderSessionId": None,
                "recipientSessionId": None,
                "senderMessageId": None,
                "recipientMessageId": None,
                "content": None,
                "_meta": None,
            },
            "content",
        ),
        (
            v1.CompactionUpdate,
            v2.schema.CompactionUpdate,
            "compaction_update",
            {"compactionId": "compact", "status": "completed"},
            {"summary": None, "error": None, "_meta": None},
            "summary",
        ),
        (
            v1.CursorUpdate,
            v2.schema.CursorUpdate,
            "cursor_update",
            {"cursorId": "cur-1"},
            {"capabilities": None, "_meta": None},
            None,
        ),
    ],
    ids=["subagent", "session-message", "compaction", "cursor"],
)
def test_v1_session_patch_wire_roundtrip(base, v2_base, tag, required, clear, array_field) -> None:
    patches: tuple[dict[str, Any], ...] = ({}, clear) if array_field is None else ({}, clear, {array_field: []})
    for patch in patches:
        fields = {**required, **patch}
        assert serialize_params(base.model_validate(fields)) == fields
        params = {"sessionId": "parent", "update": {"sessionUpdate": tag, **fields}}
        notification = SessionNotification.model_validate(params, context=WIRE_VALIDATION_CONTEXT)
        assert serialize_params(notification) == params

    v2_patch = v2_base.model_validate({**required, **clear})
    assert v2_patch.model_dump(by_alias=True, exclude_none=True) == required
    assert v2_patch.model_dump(by_alias=True, exclude_unset=True) == {**required, **clear}


def test_generated_field_descriptions_are_introspectable() -> None:
    path_description = "Absolute path to the file to read."
    assert ReadTextFileRequest.model_fields["path"].description == path_description
    assert ReadTextFileRequest.model_json_schema()["properties"]["path"]["description"] == path_description


# Curated wire edge cases inspired by coder/acp-go-sdk cases.jsonl and t3code schema tests.
@pytest.mark.parametrize(
    ("model_type", "wire", "expected"),
    [
        (
            v1.CreateElicitationResponse,
            {"action": "accept", "content": {"n": 2.0}},
            {"action": "accept", "content": {"n": 2.0}},
        ),
        (
            v1.CreateElicitationResponse,
            {"action": "accept", "content": {"n": 2}},
            {"action": "accept", "content": {"n": 2}},
        ),
        (
            v1.CreateElicitationResponse,
            {"action": "accept", "content": {}},
            {"action": "accept", "content": {}},
        ),
        (
            v1.NewSessionResponse,
            {"sessionId": "s", "configOptions": [{"id": "c", "name": "C", "type": "boolean"}]},
            {"sessionId": "s", "configOptions": []},
        ),
        (
            v1.EmbeddedResourceContentBlock,
            {"type": "resource", "resource": {"uri": "file:///a", "text": 5, "blob": "YQ=="}},
            {"type": "resource", "resource": {"uri": "file:///a", "blob": "YQ=="}},
        ),
        (
            v1.SessionNotification,
            {
                "sessionId": "s",
                "update": {
                    "sessionUpdate": "usage_update",
                    "used": 9223372036854775808,
                    "size": 18446744073709551615,
                },
            },
            {
                "sessionId": "s",
                "update": {
                    "sessionUpdate": "usage_update",
                    "used": 9223372036854775808,
                    "size": 18446744073709551615,
                },
            },
        ),
        (
            v1.CreateTerminalRequest,
            {"sessionId": "s", "command": "c", "outputByteLimit": 18446744073709551615},
            {"sessionId": "s", "command": "c", "outputByteLimit": 18446744073709551615},
        ),
        (
            v1.SessionNotification,
            {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "exec-1",
                    "status": "completed",
                    "title": None,
                    "content": None,
                },
            },
            {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "exec-1",
                    "status": "completed",
                },
            },
        ),
        (
            v1.ToolCallUpdate,
            {
                "toolCallId": "exec-1",
                "kind": None,
                "status": None,
                "title": None,
                "name": None,
                "content": None,
                "locations": None,
                "rawInput": None,
                "rawOutput": None,
                "_meta": None,
            },
            {"toolCallId": "exec-1"},
        ),
        (
            v1.SessionNotification,
            {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "session_info_update",
                    "title": "Pong",
                    "updatedAt": "2026-12-22T07:20:01.837Z",
                    "_meta": None,
                },
            },
            {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "session_info_update",
                    "title": "Pong",
                    "updatedAt": "2026-12-22T07:20:01.837Z",
                },
            },
        ),
        (
            v1.SessionNotification,
            {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "session_info_update",
                    "title": None,
                    "updatedAt": "2026-12-22T07:20:01.837Z",
                },
            },
            {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "session_info_update",
                    "title": None,
                    "updatedAt": "2026-12-22T07:20:01.837Z",
                },
            },
        ),
        (
            v1.SessionNotification,
            {
                "sessionId": "s",
                "update": {
                    "sessionUpdate": "cursor_update",
                    "cursorId": "c1",
                    "anchor": None,
                    "capabilities": None,
                    "_meta": None,
                },
            },
            {
                "sessionId": "s",
                "update": {
                    "sessionUpdate": "cursor_update",
                    "cursorId": "c1",
                    "capabilities": None,
                    "_meta": None,
                },
            },
        ),
        (
            v1.AgentRequest,
            {"id": 2, "method": "fs/read_text_file", "params": {"sessionId": "s", "path": "/a"}},
            {"id": 2, "method": "fs/read_text_file", "params": {"sessionId": "s", "path": "/a"}},
        ),
        (
            v1.ClientRequest,
            {"id": 0, "method": "initialize", "params": {"protocolVersion": 1}},
            {"id": 0, "method": "initialize", "params": {"protocolVersion": 1}},
        ),
        (
            v1.AgentResponse,
            {"id": 0, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}},
            {"id": 0, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}},
        ),
        (
            v1.ClientResponse,
            {"id": 2, "error": {"code": -32603, "message": "Internal error"}},
            {"id": 2, "error": {"code": -32603, "message": "Internal error"}},
        ),
        (
            v1.AgentNotification,
            {
                "method": "session/update",
                "params": {
                    "sessionId": "s",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hi"}},
                },
            },
            {
                "method": "session/update",
                "params": {
                    "sessionId": "s",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hi"}},
                },
            },
        ),
        (
            v1.ClientNotification,
            {"method": "session/cancel", "params": {"sessionId": "s"}},
            {"method": "session/cancel", "params": {"sessionId": "s"}},
        ),
    ],
    ids=[
        "elicitation-number-float",
        "elicitation-number-int",
        "elicitation-empty-content",
        "config-option-skip-invalid-item",
        "embedded-resource-union-fallback",
        "usage-update-u64-above-i64",
        "terminal-u64-max-output-limit",
        "tool-call-update-null-title-content",
        "tool-call-update-all-optional-null",
        "session-info-update-null-meta",
        "session-info-update-null-title-preserved",
        "cursor-update-null-anchor-capabilities",
        "envelope-agent-request",
        "envelope-client-request",
        "envelope-agent-response",
        "envelope-client-response",
        "envelope-agent-notification",
        "envelope-client-notification",
    ],
)
def test_wire_edge_case_goldens_accept_and_roundtrip(
    model_type: Any, wire: dict[str, Any], expected: dict[str, Any]
) -> None:
    parsed = TypeAdapter(model_type).validate_python(wire, context=WIRE_VALIDATION_CONTEXT)
    dumped = parsed.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
    assert dumped == expected


@pytest.mark.parametrize(
    ("model_type", "wire"),
    [
        (v1.TerminalAuthMethod, {"id": "t", "name": "Terminal", "env": {"A": None}}),
        (
            v1.HttpMcpServer,
            {"type": "http", "name": "h", "url": "https://example.com", "headers": [{"name": "A", "value": None}]},
        ),
        (v1.McpServerStdio, {"name": "s", "command": "c", "args": ["a", None], "env": []}),
        (v1.ReadTextFileRequest, {"sessionId": "s", "path": "/a", "line": -1}),
        (
            v2.schema.SetSessionConfigOptionBooleanRequest,
            {"sessionId": "s", "configId": "c", "type": "boolean", "value": "yes"},
        ),
    ],
    ids=[
        "terminal-auth-env-null-value",
        "http-mcp-header-null-value",
        "stdio-mcp-args-null-item",
        "read-file-negative-line",
        "v2-config-boolean-string-yes",
    ],
)
def test_wire_edge_case_goldens_reject_invalid_payloads(model_type: Any, wire: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(model_type).validate_python(wire, context=WIRE_VALIDATION_CONTEXT)


def test_titled_multiselect_elicitation_v1_and_v2() -> None:
    valid = _load_golden("create_elicitation_request_titled_multiselect")
    invalid = {
        "sessionId": "session-1",
        "mode": "form",
        "message": "Pick areas",
        "requestedSchema": {
            "type": "object",
            "properties": {"areas": {"type": "array", "minItems": 1, "items": {"anyOf": [{"const": "api"}]}}},
            "required": ["areas"],
        },
    }
    for req_type in (v1.CreateElicitationRequest, v2.schema.CreateElicitationRequest):
        adapter = TypeAdapter(req_type)
        parsed = adapter.validate_python(valid, context=WIRE_VALIDATION_CONTEXT)
        assert parsed.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True) == valid
        with pytest.raises(ValidationError):
            adapter.validate_python(invalid, context=WIRE_VALIDATION_CONTEXT)


@pytest.mark.parametrize(
    ("transcript_path", "schema_module", "preserve_nulls"),
    [
        (GOLDEN_DIR / "transcripts" / "v1_edit_permission_compaction.json", v1, False),
        (GOLDEN_DIR / "v2" / "nested_subagent_session_message.json", v2.schema, True),
        (GOLDEN_DIR / "v2" / "rewind_and_usage_patch.json", v2.schema, True),
    ],
    ids=[
        "v1-edit-permission-compaction",
        "v2-nested-subagent-session-message",
        "v2-rewind-and-usage-patch",
    ],
)
def test_multi_step_wire_transcript_goldens(transcript_path: Path, schema_module: Any, preserve_nulls: bool) -> None:
    entries = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert entries, f"empty transcript: {transcript_path}"
    for index, entry in enumerate(entries):
        model_cls = getattr(schema_module, entry["model"])
        payload = entry["payload"]
        parsed = model_cls.model_validate(payload, context=WIRE_VALIDATION_CONTEXT)
        if preserve_nulls:
            dumped = parsed.model_dump(mode="json", by_alias=True, exclude_unset=True)
            assert dumped == payload, f"{transcript_path.name}[{index}] ({entry['model']}) roundtrip mismatch"
        else:
            dumped = _dump_model(parsed)
            # In v1, explicit nulls on non-preserved optional fields (e.g. FileEditToolCallContent.oldText: null)
            # are omitted when re-serialized with exclude_none=True; re-validating preserves model equality.
            assert model_cls.model_validate(dumped, context=WIRE_VALIDATION_CONTEXT) == parsed, (
                f"{transcript_path.name}[{index}] ({entry['model']}) semantic mismatch"
            )

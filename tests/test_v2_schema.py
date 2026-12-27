import pytest
from pydantic import TypeAdapter, ValidationError

from acp import WIRE_VALIDATION_CONTEXT
from acp.exceptions import RequestError
from acp.experimental.v2 import PROTOCOL_VERSION, schema
from acp.experimental.v2._params import build_request
from acp.experimental.v2.interfaces import CreateElicitationRequest
from acp.experimental.v2.meta import PROTOCOL_METHODS
from acp.experimental.v2.schema import (
    AgentMessageChunk,
    IdleSessionStateUpdate,
    MessageMcpRequest,
    OtherSessionUpdate,
    TextContentBlock,
    UpdateSessionNotification,
)


def test_v2_models_fill_protocol_discriminators() -> None:
    update = AgentMessageChunk(
        message_id="message-1",
        content=TextContentBlock(text="hello"),
    )

    assert PROTOCOL_VERSION == 2
    assert PROTOCOL_METHODS == {"cancel_request": "$/cancel_request"}
    assert update.model_dump(by_alias=True, exclude_none=True) == {
        "sessionUpdate": "agent_message_chunk",
        "messageId": "message-1",
        "content": {"type": "text", "text": "hello"},
    }


def test_v2_open_union_preserves_unknown_updates() -> None:
    notification = UpdateSessionNotification.model_validate({
        "sessionId": "session-1",
        "update": {"sessionUpdate": "_vendor_status", "status": "waiting"},
    })

    assert isinstance(notification.update, OtherSessionUpdate)
    assert notification.model_dump(by_alias=True, exclude_none=True)["update"] == {
        "sessionUpdate": "_vendor_status",
        "status": "waiting",
    }


def test_v2_open_union_rejects_malformed_known_updates() -> None:
    with pytest.raises(ValidationError):
        UpdateSessionNotification.model_validate({
            "sessionId": "session-1",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "hello"},
            },
        })


def test_idle_state_preserves_failure_details_and_background_snapshot() -> None:
    wire = {
        "sessionId": "session-1",
        "update": {
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": "error",
            "error": {"code": -32603, "message": "failed"},
            "background": [],
        },
    }
    notification = UpdateSessionNotification.model_validate(wire)
    assert isinstance(notification.update, IdleSessionStateUpdate)
    assert notification.model_dump(by_alias=True, exclude_unset=True) == wire

    ignored_error = UpdateSessionNotification.model_validate(
        {
            "sessionId": "session-1",
            "update": {
                "sessionUpdate": "state_update",
                "state": "idle",
                "stopReason": "end_turn",
                "error": {"code": -32603, "message": "unexpected"},
            },
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert isinstance(ignored_error.update, IdleSessionStateUpdate)
    assert ignored_error.update.stop_reason == "end_turn"
    assert ignored_error.update.error is None
    assert ignored_error.model_dump(by_alias=True, exclude_unset=True) == {
        "sessionId": "session-1",
        "update": {
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": "end_turn",
        },
    }

    # Locally, contradictory error details on a non-error or missing stop_reason are rejected.
    with pytest.raises(ValidationError):
        IdleSessionStateUpdate(stop_reason="end_turn", error=schema.Error(code=-32603, message="unexpected"))
    with pytest.raises(ValidationError):
        IdleSessionStateUpdate(error=schema.Error(code=-32603, message="unexpected"))

    # Explicit error=None is normalized away instead of emitting null.
    cleared = IdleSessionStateUpdate(stop_reason="end_turn", error=None)
    assert cleared.error is None
    assert cleared.model_dump(by_alias=True, exclude_unset=True) == {
        "sessionUpdate": "state_update",
        "state": "idle",
        "stopReason": "end_turn",
    }

    # Custom future stop reasons may carry error details locally.
    custom = IdleSessionStateUpdate(stop_reason="_vendor/rate_limited", error=schema.Error(code=-32000, message="slow"))
    assert custom.error is not None


@pytest.mark.parametrize("mode", ["form", "url", "vendor/custom"])
@pytest.mark.parametrize("request_id", [7, None])
def test_elicitation_rejects_overlapping_scopes(mode: str, request_id: int | None) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(CreateElicitationRequest).validate_python({
            "mode": mode,
            "message": "Input",
            "sessionId": "session-1",
            "requestId": request_id,
            "requestedSchema": {"type": "object", "properties": {}},
            "elicitationId": "e",
            "url": "https://example.com/",
        })


def test_mcp_tool_call_attribution_requires_a_session() -> None:
    with pytest.raises(ValidationError):
        MessageMcpRequest.model_validate({
            "serverId": "s",
            "requestId": "r",
            "method": "tools/call",
            "toolCallId": "call",
        })


def test_proxy_response_preserves_an_opaque_successor_result() -> None:
    wire = {
        "id": 1,
        "result": {
            "protocolVersion": 2,
            "info": {"name": "agent", "version": "1"},
            "forwardedField": True,
        },
    }
    response = schema.ProxyResponse.model_validate(wire)
    assert response.model_dump(by_alias=True, exclude_unset=True) == wire


def test_available_commands_skip_invalid_entries_and_preserve_extensions() -> None:
    commands = [
        {"type": "command", "name": "plan", "description": "Make a plan"},
        {"type": "command", "name": "missing-description"},
        {"type": "_vendor/command", "name": "custom", "description": "Custom command", "opaque": 1},
    ]
    payload = {
        "sessionId": "s",
        "update": {"sessionUpdate": "available_commands_update", "availableCommands": commands},
    }
    update = UpdateSessionNotification.model_validate(payload, context=WIRE_VALIDATION_CONTEXT)
    assert update.model_dump(by_alias=True, exclude_unset=True)["update"]["availableCommands"] == [
        commands[0],
        commands[2],
    ]
    with pytest.raises(ValidationError):
        UpdateSessionNotification.model_validate(payload)


def test_cursor_anchor_resolves_known_types_and_preserves_unknown_ones() -> None:
    known = schema.CursorUpdate.model_validate({
        "cursorId": "c",
        "anchor": {"type": "user_message", "messageId": "m", "position": "before"},
    })
    assert isinstance(known.anchor, schema.UserMessageCursorAnchor)
    with pytest.raises(ValidationError):
        schema.CursorUpdate.model_validate({"cursorId": "c", "anchor": {"type": "user_message"}})

    custom = {"type": "_vendor/custom", "offset": 5}
    unknown = schema.CursorUpdate.model_validate({"cursorId": "c", "anchor": custom})
    assert isinstance(unknown.anchor, schema.OtherCursorAnchor)
    assert unknown.model_dump(by_alias=True, exclude_unset=True)["anchor"] == custom


def test_default_on_null_normalizes_only_annotated_lists() -> None:
    omitted = schema.NewSessionRequest(cwd="/work")
    explicit_null = schema.NewSessionRequest.model_validate({
        "cwd": "/work",
        "mcpServers": None,
        "additionalDirectories": None,
        "configOptions": None,
    })
    assert omitted == explicit_null
    assert explicit_null.mcp_servers == explicit_null.additional_directories == explicit_null.config_options == []
    assert explicit_null.model_dump(by_alias=True, exclude_unset=True)["mcpServers"] == []
    with pytest.raises(ValidationError):
        schema.NewSessionRequest.model_validate({"cwd": "/work", "mcpServers": {}})


def test_config_options_reject_duplicate_ids_and_malformed_boolean_values() -> None:
    option = {"type": "boolean", "configId": "thinking", "value": True}
    with pytest.raises(ValidationError):
        schema.NewSessionRequest.model_validate({"cwd": "/work", "configOptions": [option, option]})
    with pytest.raises(ValidationError):
        schema.NewSessionRequest.model_validate({"cwd": "/work", "configOptions": [{**option, "value": "true"}]})
    constructed = schema.NewSessionRequest(
        cwd="/work",
        config_options=[schema.InitialIdConfigOption(config_id="model", value="fast")],
    )
    assert constructed.config_options == [schema.InitialIdConfigOption(config_id="model", value="fast")]


def test_error_preserves_version_and_opaque_data() -> None:
    data = {"requested": 1, "supported": [2]}
    version_error = schema.Error.model_validate({"code": -32022, "message": "Version unavailable", "data": data})
    assert version_error.data == data
    parsed_data = schema.UnsupportedProtocolVersionErrorData.model_validate(version_error.data)
    assert parsed_data.model_dump(mode="json", by_alias=True, exclude_unset=True) == data
    no_data = schema.Error.model_validate({"code": -32022, "message": "Version unavailable"})
    assert no_data.data is None
    opaque = {**data, "vendor": True}
    other_error = schema.Error.model_validate({"code": -32603, "message": "Failed", "data": opaque})
    assert other_error.data == opaque


def test_accepted_elicitation_content_preserves_custom_json_values() -> None:
    content = {"name": "acp", "tags": ["a", "b"], "custom": {"nested": [1, None, True]}}
    response = TypeAdapter(schema.CreateElicitationResponse).validate_python({"action": "accept", "content": content})
    assert isinstance(response, schema.AcceptElicitationResponse)
    assert response.content == content


def test_select_config_options_use_plain_non_empty_lists() -> None:
    option = schema.SessionConfigSelectOption(value="fast", name="Fast")
    select = schema.SessionConfigSelect(current_value="fast", options=[option])
    assert select.options == [option]
    assert len(select.options) == 1
    with pytest.raises(ValidationError):
        schema.SessionConfigSelect(current_value="fast", options=[])


def test_prompt_idempotency_key_accepts_bounded_strings() -> None:
    request = schema.PromptRequest(
        session_id="s",
        prompt=[TextContentBlock(text="hi")],
        idempotency_key="retry-key",
    )
    assert request.idempotency_key == "retry-key"
    for invalid in ("", "k" * 256):
        with pytest.raises(ValidationError):
            schema.PromptRequest(session_id="s", prompt=[TextContentBlock(text="hi")], idempotency_key=invalid)


def test_malformed_patch_fields_are_omitted_while_explicit_null_clears_stay() -> None:
    notification = UpdateSessionNotification.model_validate(
        {
            "sessionId": "session-1",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tool-1",
                "name": 42,
                "title": None,
                "_meta": [],
            },
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert notification.model_dump(by_alias=True, exclude_unset=True) == {
        "sessionId": "session-1",
        "update": {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tool-1",
            "title": None,
        },
    }


def test_dual_deserialize_list_fields_fallback_and_filter() -> None:
    fallback = schema.NewSessionResponse.model_validate(
        {"sessionId": "s", "availableCommands": 123},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert fallback.available_commands is None
    assert fallback.model_dump(by_alias=True, exclude_unset=True) == {"sessionId": "s"}

    filtered = schema.NewSessionResponse.model_validate(
        {
            "sessionId": "s",
            "availableCommands": [
                {"type": "command", "name": "plan", "description": "Plan"},
                {"type": "command", "name": "missing-description"},
            ],
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert [cmd.name for cmd in filtered.available_commands or []] == ["plan"]


def test_reusable_v2_union_aliases_validate_known_variants() -> None:
    assert isinstance(
        TypeAdapter(schema.SessionUpdate).validate_python({
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": "end_turn",
        }),
        IdleSessionStateUpdate,
    )
    assert isinstance(
        TypeAdapter(schema.ContentBlock).validate_python({"type": "text", "text": "hi"}),
        TextContentBlock,
    )
    assert isinstance(
        TypeAdapter(schema.StateUpdate).validate_python({"state": "running"}),
        schema.RunningState,
    )
    assert isinstance(
        TypeAdapter(schema.BackgroundWork).validate_python({"type": "terminal", "terminalId": "t1"}),
        schema.TerminalBackgroundWork,
    )
    assert isinstance(
        TypeAdapter(schema.AvailableCommand).validate_python({
            "type": "command",
            "name": "plan",
            "description": "Make a plan",
        }),
        schema.SlashCommand,
    )


def test_replay_from_start_constructor_fills_discriminator() -> None:
    request = schema.ResumeSessionRequest(session_id="s", cwd="/work", replay_from=schema.ReplayFromStartVariant())
    assert request.model_dump(by_alias=True, exclude_unset=True)["replayFrom"] == {"type": "start"}


@pytest.mark.parametrize("stop_reason", [[], {}])
def test_idle_state_salvages_unhashable_stop_reason(stop_reason: object) -> None:
    error = {"code": -32603, "message": "failed"}
    update = IdleSessionStateUpdate.model_validate(
        {
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": stop_reason,
            "error": error,
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert update.stop_reason is None
    assert update.model_dump(by_alias=True, exclude_unset=True) == {
        "sessionUpdate": "state_update",
        "state": "idle",
        "error": error,
    }


@pytest.mark.parametrize("options", [[], [{}]])
def test_select_group_requires_options_after_item_filtering(options: list[dict[str, str]]) -> None:
    with pytest.raises(ValidationError):
        schema.SessionConfigSelectGroup.model_validate(
            {"groupId": "g", "name": "Group", "options": options},
            context=WIRE_VALIDATION_CONTEXT,
        )


def test_select_group_retains_valid_options() -> None:
    option = {"value": "fast", "name": "Fast"}
    group = schema.SessionConfigSelectGroup.model_validate(
        {"groupId": "g", "name": "Group", "options": [{}, option]},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert group.options == [schema.SessionConfigSelectOption.model_validate(option)]


def test_local_validation_rejects_invalid_v2_fields_and_outgoing_builders() -> None:
    with pytest.raises(ValidationError):
        schema.ToolCallLocation(path="/p", line=0)

    with pytest.raises(ValidationError):
        schema.ToolCallLocation.model_validate({"path": "/p", "line": 0})

    with pytest.raises(ValidationError):
        IdleSessionStateUpdate(stop_reason=[])  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        build_request(
            schema.UpdateSessionNotification,
            {
                "session_id": "s",
                "update": {
                    "sessionUpdate": "available_commands_update",
                    "availableCommands": [{"type": "command", "name": "missing-description"}],
                },
            },
            {},
        )

    with pytest.raises(ValidationError):
        schema.QuotaPool(pool_id="plan", meters=[{"bogus": 1}])  # type: ignore[list-item]

    with pytest.raises(ValidationError):
        schema.QuotaPool(pool_id="plan", meters=[], url="not-a-uri")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        schema.QuotaMeter(meter_id="m", resets_at="not-a-datetime")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        schema.Usage(total_tokens=10, input_tokens=-1)

    with pytest.raises(ValidationError):
        schema.CumulativeUsage(total_tokens=10, models=[{"bogus": 1}])  # type: ignore[list-item]

    salvaged_location = schema.ToolCallLocation.model_validate(
        {"path": "/p", "line": 0}, context=WIRE_VALIDATION_CONTEXT
    )
    assert salvaged_location.line is None
    assert "line" not in salvaged_location.model_fields_set

    # v2 RootModel respects local vs. wire validation: locally AgentResponse does not
    # salvage malformed NewSessionResponse fields, whereas wire context does.
    malformed_resp = {"id": 1, "result": {"sessionId": "s", "availableCommands": 123}}
    local_resp = schema.AgentResponse(malformed_resp)  # type: ignore[arg-type]
    assert isinstance(local_resp.root, schema.AgentResponseMessage)
    assert not isinstance(local_resp.root.result, schema.NewSessionResponse)
    local_validated = schema.AgentResponse.model_validate(malformed_resp)
    assert isinstance(local_validated.root, schema.AgentResponseMessage)
    assert not isinstance(local_validated.root.result, schema.NewSessionResponse)

    wire_resp = schema.AgentResponse.model_validate(malformed_resp, context=WIRE_VALIDATION_CONTEXT)
    assert isinstance(wire_resp.root, schema.AgentResponseMessage)
    assert isinstance(wire_resp.root.result, schema.NewSessionResponse)
    assert wire_resp.root.result.available_commands is None


def test_beta8_session_updates_and_reserved_tags() -> None:
    for bad_update in ({"sessionUpdate": "session_rewound"}, {"sessionUpdate": "token_usage"}):
        with pytest.raises(ValidationError):
            UpdateSessionNotification.model_validate({"sessionId": "s", "update": bad_update})

    rewound = TypeAdapter(schema.SessionUpdate).validate_python({
        "sessionUpdate": "session_rewound",
        "cursorId": "cursor-1",
    })
    assert isinstance(rewound, schema.SessionRewoundUpdate)
    assert rewound.cursor_id == "cursor-1"

    token_usage = TypeAdapter(schema.SessionUpdate).validate_python({
        "sessionUpdate": "token_usage",
        "usage": {"totalTokens": 120},
        "model": "gpt-5",
    })
    assert isinstance(token_usage, schema.TokenUsageUpdate)
    assert token_usage.usage.total_tokens == 120
    assert token_usage.usage.input_tokens is None
    assert token_usage.usage.output_tokens is None
    assert token_usage.model == "gpt-5"

    assert "usage" not in schema.IdleStateUpdate.model_fields


def test_beta8_usage_update_patch_and_cumulative_usage() -> None:
    cumulative_only = schema.UsageUpdate(
        cumulative_usage=schema.CumulativeUsage(
            total_tokens=200,
            models=[schema.ModelUsage(model="m-1", usage=schema.Usage(total_tokens=200))],
        )
    )
    assert cumulative_only.model_dump(mode="json", by_alias=True, exclude_unset=True) == {
        "sessionUpdate": "usage_update",
        "cumulativeUsage": {"totalTokens": 200, "models": [{"model": "m-1", "usage": {"totalTokens": 200}}]},
    }

    wire_patch = UpdateSessionNotification.model_validate(
        {
            "sessionId": "s",
            "update": {
                "sessionUpdate": "usage_update",
                "used": None,
                "cost": "malformed",
                "cumulativeUsage": "malformed",
            },
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert wire_patch.model_dump(mode="json", by_alias=True, exclude_unset=True) == {
        "sessionId": "s",
        "update": {"sessionUpdate": "usage_update", "used": None},
    }

    explicit_clears = schema.UsageUpdate(used=None, cumulative_usage=None)
    assert explicit_clears.model_dump(mode="json", by_alias=True, exclude_unset=True) == {
        "sessionUpdate": "usage_update",
        "used": None,
        "cumulativeUsage": None,
    }
    assert explicit_clears.model_dump(mode="json", by_alias=True, exclude_none=True) == {
        "sessionUpdate": "usage_update",
    }

    with pytest.raises(ValidationError):
        UpdateSessionNotification.model_validate({
            "sessionId": "s",
            "update": {"sessionUpdate": "usage_update", "used": -1},
        })


def test_beta8_quota_models_and_error_data() -> None:
    wire_response = schema.QuotaStatusResponse.model_validate(
        {
            "pools": [
                {"bogus": True},
                {
                    "poolId": "plan",
                    "url": "not-a-uri",
                    "state": "available",
                    "meters": [
                        {"bogus": True},
                        {"meterId": "5h", "usedPercent": 25.0, "resetsAt": "invalid", "status": "ok"},
                    ],
                },
            ]
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert len(wire_response.pools) == 1
    assert wire_response.pools[0].url is None
    assert len(wire_response.pools[0].meters) == 1
    assert wire_response.pools[0].meters[0].resets_at is None
    assert wire_response.pools[0].meters[0].used_percent == 25.0

    quota_err = schema.Error.model_validate({
        "code": -32003,
        "message": "Quota exceeded",
        "data": {"poolId": "plan", "meterId": "5h", "resetsAt": "2026-12-22T00:00:00Z"},
    })
    parsed_data = schema.QuotaExceededErrorData.model_validate(quota_err.data)
    assert parsed_data.pool_id == "plan"
    assert parsed_data.meter_id == "5h"
    assert parsed_data.resets_at is not None
    req_err = RequestError.quota_exceeded(parsed_data)
    assert req_err.code == -32003
    assert req_err.to_error_obj()["data"] == {
        "poolId": "plan",
        "meterId": "5h",
        "resetsAt": "2026-12-22T00:00:00Z",
    }

    overloaded = schema.Error.model_validate({"code": -32004, "message": "Overloaded"})
    assert overloaded.code == -32004

    agent_caps = schema.AgentCapabilities(quota=schema.QuotaCapabilities())
    client_caps = schema.ClientCapabilities(
        session=schema.ClientSessionCapabilities(rewind=schema.SessionRewindCapabilities())
    )
    cursor_caps = schema.CursorCapabilities(rewind=schema.CursorRewindCapabilities())
    assert agent_caps.quota is not None
    assert client_caps.session is not None and client_caps.session.rewind is not None
    assert cursor_caps.rewind is not None

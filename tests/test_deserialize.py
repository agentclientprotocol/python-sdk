"""Public v1/v2 schema contracts for explicit wire validation vs. local validation."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field, TypeAdapter, ValidationError

import acp
from acp import WIRE_VALIDATION_CONTEXT
from acp._transport import memory_transport_pair
from acp.agent.connection import AgentSideConnection
from acp.experimental import v2
from acp.schema import (
    AvailableCommandInput,
    CumulativeUsage,
    HttpHeader,
    HttpMcpServer,
    InitializeRequest,
    LoadSessionRequest,
    McpResultResponse,
    McpServerHttp,
    McpServerStdio,
    MessageMcpResponse,
    NewSessionRequest,
    QuotaMeter,
    QuotaPool,
    QuotaStatusResponse,
    QuotaStatusUpdateNotification,
    SessionNotification,
    SseMcpServer,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallUpdate,
    Usage,
    UsageUpdate,
    WriteTextFileRequest,
)
from acp.utils import serialize_params


def test_meta_is_salvaged_to_none_on_wire() -> None:
    payload = {
        "sessionId": "s",
        "path": "/p",
        "content": "x",
        "_meta": "not-a-dict",
    }
    request = WriteTextFileRequest.model_validate(payload, context=WIRE_VALIDATION_CONTEXT)
    assert request.field_meta is None
    assert "field_meta" not in request.model_fields_set

    with pytest.raises(ValidationError):
        WriteTextFileRequest.model_validate(payload)


def test_default_on_error_field_is_salvaged_on_wire() -> None:
    # Schema 1.33 dropped x-deserialize-default-on-error from ReadTextFileRequest.line; ToolCallLocation.line keeps it.
    salvaged = ToolCallLocation.model_validate({"path": "/p", "line": "nan"}, context=WIRE_VALIDATION_CONTEXT)
    assert salvaged.line is None
    assert "line" not in salvaged.model_fields_set

    kept = ToolCallLocation.model_validate({"path": "/p", "line": 5}, context=WIRE_VALIDATION_CONTEXT)
    assert kept.line == 5

    with pytest.raises(ValidationError):
        ToolCallLocation.model_validate({"path": "/p", "line": "nan"})


def test_defaulted_session_patch_fields_are_not_forwarded_as_clears() -> None:
    message = {"sessionUpdate": "session_message", "messageId": "msg", "recipientSessionId": None}
    notification = SessionNotification.model_validate(
        {"sessionId": "parent", "update": {**message, "senderSessionId": 42, "content": {}, "_meta": "bad"}},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert notification.update.model_fields_set == {"session_update", "message_id", "recipient_session_id"}
    assert serialize_params(notification)["update"] == message


def test_skip_invalid_items_on_generated_model() -> None:
    good = {"type": "content", "content": {"type": "text", "text": "ok"}}
    payload = {"toolCallId": "t", "content": [good, {"bogus": 1}]}
    update = ToolCallUpdate.model_validate(payload, context=WIRE_VALIDATION_CONTEXT)
    assert len(update.content or []) == 1

    with pytest.raises(ValidationError):
        ToolCallUpdate.model_validate(payload)


def test_dual_annotated_optional_list_salvages_a_malformed_container_on_wire() -> None:
    payload = {"toolCallId": "t", "locations": {"path": "/p"}}
    update = ToolCallUpdate.model_validate(payload, context=WIRE_VALIDATION_CONTEXT)
    assert update.locations is None

    with pytest.raises(ValidationError):
        ToolCallUpdate.model_validate(payload)


def test_tool_call_update_rejects_incompatible_local_location_model() -> None:
    with pytest.raises(ValidationError):
        ToolCallUpdate(
            tool_call_id="t",
            locations=[ToolCallLocation(path="/p"), TextContentBlock(text="x")],  # type: ignore[list-item]
        )

    # Even in wire mode, preconstructed incompatible model instances are not silently discarded.
    with pytest.raises(ValidationError):
        ToolCallUpdate.model_validate(
            {"toolCallId": "t", "locations": [ToolCallLocation(path="/p"), TextContentBlock(text="x")]},
            context=WIRE_VALIDATION_CONTEXT,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "handler", "model", "params"),
    [
        ("session/new", "new_session", NewSessionRequest, {"cwd": "/w"}),
        ("session/load", "load_session", LoadSessionRequest, {"cwd": "/w", "sessionId": "A"}),
    ],
)
async def test_required_mcp_servers_default_on_null_only_on_wire(agent, method, handler, model, params) -> None:
    client, server = memory_transport_pair()
    record = AsyncMock(wraps=getattr(agent, handler))
    setattr(agent, handler, record)

    async def request(name: str, payload: dict[str, Any]) -> dict[str, Any]:
        await client.send({"jsonrpc": "2.0", "id": 1, "method": name, "params": payload})
        reply = await asyncio.wait_for(client.receive(), timeout=2)
        assert reply is not None
        return reply

    null_params = {**params, "mcpServers": None}
    with pytest.raises(ValidationError):
        model(**null_params)
    with pytest.raises(ValidationError):
        model.model_validate(null_params)

    async with AgentSideConnection(agent, server):
        assert (await request("initialize", {"protocolVersion": 1}))["result"]["protocolVersion"] == 1
        assert "result" in await request(method, {**params, "mcpServers": []})
        assert "result" in await request(method, null_params)
        assert (await request(method, params))["error"]["code"] == -32602
        assert (await request(method, {**params, "mcpServers": [{}]}))["error"]["code"] == -32602
    assert [call.kwargs["mcp_servers"] for call in record.await_args_list] == [[], []]


@pytest.mark.parametrize(
    ("model", "field", "server"),
    [
        (McpServerStdio, "args", {"name": "tool", "command": "echo", "env": []}),
        (McpServerStdio, "env", {"name": "tool", "command": "echo", "args": []}),
        (HttpMcpServer, "headers", {"type": "http", "name": "tool", "url": "http://localhost/"}),
        (SseMcpServer, "headers", {"type": "sse", "name": "tool", "url": "http://localhost/"}),
    ],
)
def test_required_mcp_server_arrays_default_on_null_only_on_wire(model, field, server) -> None:
    null_server = {**server, field: None}
    with pytest.raises(ValidationError):
        model(**null_server)
    with pytest.raises(ValidationError):
        model.model_validate(null_server)

    def parse(entry: dict[str, Any]) -> NewSessionRequest:
        return NewSessionRequest.model_validate({"cwd": "/w", "mcpServers": [entry]}, context=WIRE_VALIDATION_CONTEXT)

    empty_server = {**server, field: []}
    assert parse(null_server).mcp_servers == parse(empty_server).mcp_servers == [model(**empty_server)]
    with pytest.raises(ValidationError):
        parse(server)
    with pytest.raises(ValidationError):
        parse({**server, field: [{}]})


def test_new_session_request_rejects_untagged_mcp_server_instance() -> None:
    headers = [HttpHeader(name="Authorization", value="Bearer x")]
    untagged = McpServerHttp(name="m", url="http://127.0.0.1:1/mcp", headers=headers)
    with pytest.raises(ValidationError):
        NewSessionRequest(cwd="/w", mcp_servers=[untagged])  # type: ignore[list-item]
    ok = NewSessionRequest(
        cwd="/w", mcp_servers=[HttpMcpServer(name="m", url="http://127.0.0.1:1/mcp", headers=headers)]
    )
    assert [s.name for s in ok.mcp_servers] == ["m"]
    # Incoming JSON is unchanged: the same fields as a dict parse (type defaults to "http"),
    # and since schema 1.33 (`mcpServers` is no longer `x-deserialize-skip-invalid-items`) a
    # malformed server is an error, not skipped.
    wire = NewSessionRequest.model_validate(
        {"cwd": "/w", "mcpServers": [{"name": "m", "url": "u", "headers": []}]},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert [s.name for s in wire.mcp_servers] == ["m"]
    with pytest.raises(ValidationError):
        NewSessionRequest.model_validate(
            {
                "cwd": "/w",
                "mcpServers": [{"name": "m", "url": "u", "headers": []}, {"bogus": 1}],
            },
            context=WIRE_VALIDATION_CONTEXT,
        )


def test_local_entry_points_reject_invalid_default_on_error_fields() -> None:
    with pytest.raises(ValidationError):
        ToolCallProgress(tool_call_id="t", status="running")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolCallUpdate(tool_call_id="t", kind="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolCallLocation(path="/p", line="nan")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        WriteTextFileRequest(session_id="s", path="/p", content="x", field_meta="not-a-dict")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolCallUpdate(tool_call_id="t", locations=[{"path": "/p", "line": "nan"}])  # type: ignore[list-item]

    with pytest.raises(ValidationError):
        ToolCallUpdate.model_validate({"toolCallId": "t", "status": "running", "kind": "bogus"})

    with pytest.raises(ValidationError):
        ToolCallUpdate.model_validate_json('{"toolCallId":"t","status":"running","kind":"bogus"}')

    with pytest.raises(ValidationError):
        TypeAdapter(ToolCallUpdate).validate_python({"toolCallId": "t", "status": "running"})


def test_local_entry_points_reject_invalid_list_items() -> None:
    with pytest.raises(ValidationError):
        ToolCallUpdate(tool_call_id="t", content=[{"bogus": 1}])  # type: ignore[list-item]


def test_root_model_respects_local_vs_wire_validation() -> None:
    malformed = {"hint": "Enter command", "_meta": "not-a-dict"}
    with pytest.raises(ValidationError):
        AvailableCommandInput(malformed)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AvailableCommandInput.model_validate(malformed)

    wire = AvailableCommandInput.model_validate(malformed, context=WIRE_VALIDATION_CONTEXT)
    assert wire.root.field_meta is None
    assert "field_meta" not in wire.root.model_fields_set


def test_coerce_protocol_version_is_wire_only() -> None:
    with pytest.raises(ValidationError):
        InitializeRequest(protocol_version="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        InitializeRequest.model_validate({"protocolVersion": "bogus"})

    wire = InitializeRequest.model_validate({"protocolVersion": "bogus"}, context=WIRE_VALIDATION_CONTEXT)
    assert wire.protocol_version == 1
    assert (
        InitializeRequest.model_validate({"protocolVersion": "2"}, context=WIRE_VALIDATION_CONTEXT).protocol_version
        == 2
    )


def test_explicit_wire_context_salvages_consistently() -> None:
    from_model = ToolCallUpdate.model_validate(
        {"toolCallId": "t", "status": "running", "kind": "bogus"},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert from_model.status is None
    assert from_model.kind is None

    from_json = ToolCallUpdate.model_validate_json(
        '{"toolCallId":"t","status":"running","kind":"bogus"}',
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert from_json.status is None
    assert from_json.kind is None

    adapter = TypeAdapter(ToolCallUpdate)
    from_adapter = adapter.validate_python({"toolCallId": "t", "status": "running"}, context=WIRE_VALIDATION_CONTEXT)
    assert from_adapter.status is None

    from_adapter_json = adapter.validate_json(
        b'{"toolCallId":"t","status":"running"}',
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert from_adapter_json.status is None

    from_union = TypeAdapter(MessageMcpResponse).validate_python(
        {"result": "ok", "_meta": "bad"},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert isinstance(from_union, McpResultResponse)
    assert from_union.field_meta is None

    from_union_json = TypeAdapter(v2.schema.SessionUpdate).validate_json(
        '{"sessionUpdate":"state_update","state":"idle","stopReason":"end_turn","error":{"code":-32603,"message":"x"}}',
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert isinstance(from_union_json, v2.schema.IdleSessionStateUpdate)
    assert from_union_json.error is None

    from_context = ToolCallUpdate.model_validate(
        {"toolCallId": "t", "status": "running"},
        context={**WIRE_VALIDATION_CONTEXT, "custom": 1},
    )
    assert from_context.status is None

    assert acp.WIRE_VALIDATION_CONTEXT is v2.WIRE_VALIDATION_CONTEXT


def test_wire_validation_inside_local_default_factory_is_isolated() -> None:
    class Container(PydanticBaseModel):
        wire_update: ToolCallUpdate = Field(
            default_factory=lambda: ToolCallUpdate.model_validate(
                {"toolCallId": "t", "status": "running"},
                context=WIRE_VALIDATION_CONTEXT,
            )
        )
        local_location: ToolCallLocation

    ok = Container(local_location=ToolCallLocation(path="/p", line=1))
    assert ok.wire_update.status is None

    with pytest.raises(ValidationError):
        Container(local_location={"path": "/p", "line": "nan"})  # type: ignore[arg-type]


def test_nested_defaulted_fields_do_not_clobber_parent_or_child() -> None:
    # Parent explicit _meta, child malformed _meta
    notif = SessionNotification.model_validate(
        {
            "sessionId": "s",
            "_meta": {"trace": "parent"},
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "t",
                "_meta": "bad",
                "locations": [{"path": "/p", "line": "nan", "_meta": {"trace": "loc"}}],
            },
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert "field_meta" in notif.model_fields_set
    assert notif.field_meta == {"trace": "parent"}
    assert isinstance(notif.update, ToolCallProgress)
    assert "field_meta" not in notif.update.model_fields_set
    assert notif.update.locations is not None
    assert "line" not in notif.update.locations[0].model_fields_set
    assert "field_meta" in notif.update.locations[0].model_fields_set

    # Parent malformed _meta, child explicit null _meta
    notif_reverse = SessionNotification.model_validate(
        {
            "sessionId": "s",
            "_meta": "bad",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "t",
                "_meta": None,
            },
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert "field_meta" not in notif_reverse.model_fields_set
    assert isinstance(notif_reverse.update, ToolCallProgress)
    assert "field_meta" in notif_reverse.update.model_fields_set
    assert notif_reverse.update.field_meta is None


@pytest.mark.asyncio
async def test_sdk_incoming_boundaries_salvage_wire_payloads() -> None:
    from acp.agent.router import build_agent_router
    from acp.experimental.v2._router import MethodRouter
    from acp.experimental.v2.interfaces import Client as V2Client
    from acp.utils import validate_model

    received_v1: list[int] = []

    class V1Agent:
        async def initialize(self, protocol_version: int, **kwargs: object) -> acp.InitializeResponse:
            received_v1.append(protocol_version)
            return acp.InitializeResponse(protocol_version=protocol_version)

    v1_router = build_agent_router(V1Agent())  # type: ignore[arg-type]
    await v1_router("initialize", {"protocolVersion": "bogus", "_meta": "bad"}, False)
    assert received_v1 == [1]

    v1_resp = validate_model({"protocolVersion": 1, "_meta": "bad"}, acp.InitializeResponse)
    assert v1_resp.field_meta is None

    received_v2: list[v2.schema.IdleSessionStateUpdate] = []

    class RecordingV2Client:
        async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
            assert isinstance(update, v2.schema.IdleSessionStateUpdate)
            received_v2.append(update)

    v2_router = MethodRouter(RecordingV2Client(), V2Client)
    await v2_router(
        "session/update",
        {
            "sessionId": "s",
            "update": {
                "sessionUpdate": "state_update",
                "state": "idle",
                "stopReason": "end_turn",
                "error": {"code": -32603, "message": "ignored-on-wire"},
                "_meta": "bad",
            },
        },
        True,
    )
    assert len(received_v2) == 1
    assert received_v2[0].error is None
    assert "field_meta" not in received_v2[0].model_fields_set


def test_quota_and_usage_lenient_wire_vs_strict_constructor() -> None:
    # Wire deserialization skips invalid pools/meters and salvages bad optional fields.
    response = QuotaStatusResponse.model_validate(
        {
            "pools": [
                {"bogus": True},
                {
                    "poolId": "plan",
                    "url": "not-a-uri",
                    "meters": [
                        {"bogus": True},
                        {"meterId": "5h", "resetsAt": "not-a-date", "usedPercent": "bad"},
                    ],
                },
            ]
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert len(response.pools) == 1
    assert response.pools[0].url is None
    assert len(response.pools[0].meters) == 1
    assert response.pools[0].meters[0].resets_at is None
    assert response.pools[0].meters[0].used_percent is None

    notification = QuotaStatusUpdateNotification.model_validate(
        {"pools": [{"bogus": True}, {"poolId": "p", "meters": []}]},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert [p.pool_id for p in notification.pools] == ["p"]

    # Local construction and bare model_validate reject invalid fields and invalid list items.
    with pytest.raises(ValidationError):
        QuotaPool(pool_id="plan", url="not-a-uri", meters=[])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuotaMeter(meter_id="5h", resets_at="not-a-date")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuotaStatusResponse(pools=[{"bogus": True}])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        QuotaStatusResponse.model_validate({"pools": [{"bogus": True}]})
    with pytest.raises(ValidationError):
        Usage(total_tokens=10, input_tokens=-1)
    with pytest.raises(ValidationError):
        CumulativeUsage(total_tokens=10, models=[{"bogus": True}])  # type: ignore[list-item]

    # Malformed cumulativeUsage on the wire is salvaged AND removed from model_fields_set,
    # while explicit null remains in model_fields_set and serializes as null.
    salvaged_usage = Usage.model_validate(
        {"totalTokens": 10, "inputTokens": -1, "outputTokens": "bad"},
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert salvaged_usage.total_tokens == 10
    assert salvaged_usage.input_tokens is None
    assert salvaged_usage.output_tokens is None
    assert "input_tokens" not in salvaged_usage.model_fields_set

    salvaged_update = UsageUpdate.model_validate(
        {
            "sessionUpdate": "usage_update",
            "used": 10,
            "size": 100,
            "cumulativeUsage": {"bad": 1},
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert salvaged_update.cumulative_usage is None
    assert "cumulative_usage" not in salvaged_update.model_fields_set
    assert "cumulativeUsage" not in salvaged_update.model_dump(mode="json", by_alias=True, exclude_none=True)

    cleared_update = UsageUpdate.model_validate(
        {
            "sessionUpdate": "usage_update",
            "used": 10,
            "size": 100,
            "cumulativeUsage": None,
        },
        context=WIRE_VALIDATION_CONTEXT,
    )
    assert cleared_update.cumulative_usage is None
    assert "cumulative_usage" in cleared_update.model_fields_set
    assert cleared_update.model_dump(mode="json", by_alias=True, exclude_none=True)["cumulativeUsage"] is None

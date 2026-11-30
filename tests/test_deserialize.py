"""Public v1 schema contracts for lenient deserialization."""

import pytest
from pydantic import ValidationError

from acp.schema import (
    HttpHeader,
    HttpMcpServer,
    McpServerHttp,
    NewSessionRequest,
    TextContentBlock,
    ToolCallLocation,
    ToolCallUpdate,
    WriteTextFileRequest,
)


def test_meta_is_salvaged_to_none() -> None:
    request = WriteTextFileRequest.model_validate({
        "sessionId": "s",
        "path": "/p",
        "content": "x",
        "_meta": "not-a-dict",
    })
    assert request.field_meta is None


def test_default_on_error_field_is_salvaged() -> None:
    # Schema 1.33 dropped x-deserialize-default-on-error from ReadTextFileRequest.line; ToolCallLocation.line keeps it.
    salvaged = ToolCallLocation.model_validate({"path": "/p", "line": "nan"})
    assert salvaged.line is None
    kept = ToolCallLocation.model_validate({"path": "/p", "line": 5})
    assert kept.line == 5


def test_skip_invalid_items_on_generated_model() -> None:
    good = {"type": "content", "content": {"type": "text", "text": "ok"}}
    update = ToolCallUpdate.model_validate({"toolCallId": "t", "content": [good, {"bogus": 1}]})
    assert len(update.content or []) == 1


def test_dual_annotated_optional_list_salvages_a_malformed_container() -> None:
    update = ToolCallUpdate.model_validate({"toolCallId": "t", "locations": {"path": "/p"}})
    assert update.locations is None


def test_tool_call_update_rejects_incompatible_local_location_model() -> None:
    with pytest.raises(ValidationError):
        ToolCallUpdate(
            tool_call_id="t",
            locations=[ToolCallLocation(path="/p"), TextContentBlock(text="x")],  # type: ignore[list-item]
        )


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
    wire = NewSessionRequest.model_validate({"cwd": "/w", "mcpServers": [{"name": "m", "url": "u", "headers": []}]})
    assert [s.name for s in wire.mcp_servers] == ["m"]
    with pytest.raises(ValidationError):
        NewSessionRequest.model_validate({
            "cwd": "/w",
            "mcpServers": [{"name": "m", "url": "u", "headers": []}, {"bogus": 1}],
        })

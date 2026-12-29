"""Exercise v1 methods added after the original session/terminal API."""

import asyncio
import inspect
from datetime import datetime, timezone
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from acp import PROTOCOL_VERSION, connect_to_agent, schema
from acp._transport import Transport, memory_transport_pair
from acp.agent.connection import AgentSideConnection
from acp.client.connection import ClientSideConnection
from acp.connection import Connection
from acp.exceptions import RequestError
from acp.interfaces import Agent, Client
from acp.meta import AGENT_METHODS, CLIENT_METHODS

REQUESTS = [
    ("delete_session", "session/delete", {"session_id": "s"}, schema.DeleteSessionResponse()),
    ("list_providers", "providers/list", {}, schema.ListProvidersResponse(providers=[])),
    (
        "set_provider",
        "providers/set",
        {"provider_id": "p", "api_type": "custom", "base_url": "https://example.com", "headers": {"X-Test": "test"}},
        schema.SetProviderResponse(),
    ),
    ("disable_provider", "providers/disable", {"provider_id": "p"}, schema.DisableProviderResponse()),
    ("logout", "logout", {}, schema.LogoutResponse()),
    ("archive_session", "session/archive", {"session_id": "s"}, schema.ArchiveSessionResponse()),
    ("unarchive_session", "session/unarchive", {"session_id": "s"}, schema.UnarchiveSessionResponse()),
    ("session_status", "session/status", {"session_id": "s"}, schema.SessionStatusResponse(status="open")),
    (
        "session_options",
        "session/options",
        {"cwd": "/w", "additional_directories": ["/x"], "session_id": "s"},
        schema.SessionOptionsResponse(config_options=[]),
    ),
    (
        "set_session_title",
        "session/set_title",
        {"session_id": "s", "title": "t"},
        schema.SetSessionTitleResponse(title="t"),
    ),
    ("auth_status", "auth/status", {}, schema.AuthStatusResponse(state="authenticated")),
    ("quota_status", "quota/status", {}, schema.QuotaStatusResponse(pools=[])),
]


def test_all_schema_methods_are_routed_and_exposed() -> None:
    agent_routes = {
        member.__route__.method: name for name, member in inspect.getmembers(Agent) if hasattr(member, "__route__")
    }
    client_routes = {
        member.__route__.method: name for name, member in inspect.getmembers(Client) if hasattr(member, "__route__")
    }
    assert set(AGENT_METHODS.values()) == set(agent_routes)
    assert set(CLIENT_METHODS.values()) == set(client_routes)
    for name in agent_routes.values():
        assert hasattr(ClientSideConnection, name), f"ClientSideConnection missing {name}"
    for name in client_routes.values():
        assert hasattr(AgentSideConnection, name), f"AgentSideConnection missing {name}"


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "wire_method", "params", "response"), REQUESTS)
async def test_agent_request_roundtrip(server, agent, client, name, wire_method, params, response):
    handler = AsyncMock(return_value=response)

    # Python 3.10 cannot inspect the signature of a bare AsyncMock.
    async def handle(**kwargs):
        return await handler(**kwargs)

    setattr(agent, name, handle)
    events = []
    async with (
        AgentSideConnection(agent, server.server_writer, server.server_reader, use_unstable_protocol=True),
        connect_to_agent(
            client, server.client_writer, server.client_reader, use_unstable_protocol=True, observers=[events.append]
        ) as connection,
    ):
        result = await asyncio.wait_for(getattr(connection, name)(**params, trace="test"), timeout=1)
    assert result == response
    assert events[0].message["method"] == wire_method
    assert handler.await_args is not None
    assert handler.await_args.kwargs.items() >= (params | {"trace": "test"}).items()


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, {}, {"tools": []}, [1, "x"], False, 42])
async def test_mcp_requests_and_notifications_share_method(connect, agent, client, result):
    received = asyncio.Event()

    async def notify_mcp(**kwargs):
        assert kwargs == {
            "server_id": "s",
            "request_id": "r",
            "method": "notifications/progress",
            "params": None,
            "trace": "test",
        }
        received.set()

    agent.notify_mcp = notify_mcp
    client.mcp_message = AsyncMock(return_value=schema.McpResultResponse(result=result))
    agent_side, client_side = connect(use_unstable_protocol=True)
    response = await agent_side.mcp_message(
        server_id="s",
        request_id="r",
        method="tools/list",
        params={"cursor": "next"},
        session_id="sess",
        tool_call_id="call",
        trace="test",
    )
    assert isinstance(response, schema.McpResultResponse)
    assert response.result == result
    client.mcp_message.assert_awaited_once_with(
        server_id="s",
        request_id="r",
        method="tools/list",
        params={"cursor": "next"},
        session_id="sess",
        tool_call_id="call",
        trace="test",
    )
    await client_side.notify_mcp(server_id="s", request_id="r", method="notifications/progress", trace="test")
    await asyncio.wait_for(received.wait(), 2)


@pytest.mark.asyncio
async def test_delete_session_empty_and_legacy_response(connect, agent):
    agent.delete_session = AsyncMock(return_value=None)
    _, connection = connect(use_unstable_protocol=True)
    with pytest.warns(DeprecationWarning):
        result = await connection.deleteSession(schema.DeleteSessionRequest(session_id="s"))
    assert result == schema.DeleteSessionResponse()
    agent.delete_session.assert_awaited_once_with(session_id="s")


async def _initialize_v1(peer: Transport) -> None:
    await peer.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}})
    response = await asyncio.wait_for(peer.receive(), timeout=2)
    assert response is not None
    assert response["id"] == 0
    assert response["result"]["protocolVersion"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "method", "unstable", "result"),
    [
        ("list_sessions", "session/list", False, schema.ListSessionsResponse(sessions=[])),
        ("auth_status", "auth/status", False, schema.AuthStatusResponse(state="authenticated")),
        ("logout", "logout", False, schema.LogoutResponse()),
        ("quota_status", "quota/status", True, schema.QuotaStatusResponse(pools=[])),
        ("list_providers", "providers/list", True, schema.ListProvidersResponse(providers=[])),
    ],
)
async def test_empty_request_params(agent, name, method, unstable, result):
    calls = []

    async def handle(**kwargs):
        calls.append(kwargs)
        return result

    setattr(agent, name, handle)
    peer, transport = memory_transport_pair()
    async with AgentSideConnection(agent, transport, use_unstable_protocol=unstable):
        await _initialize_v1(peer)
        for request_id, fields in enumerate([{}, {"params": None}, {"params": {}}], start=1):
            await peer.send({"jsonrpc": "2.0", "id": request_id, "method": method, **fields})
            assert await asyncio.wait_for(peer.receive(), timeout=2) == {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": result.model_dump(by_alias=True, exclude_none=True),
            }
            assert len(calls) == request_id
            assert calls[-1] == calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "method", "fields", "code"),
    [
        ("list_sessions", "session/list", {"params": []}, -32602),
        ("list_sessions", "session/list", {"params": False}, -32602),
        ("new_session", "session/new", {}, -32602),
        ("new_session", "session/new", {"params": None}, -32602),
        ("new_session", "session/new", {"params": {}}, -32602),
        pytest.param(
            "quota_status",
            "quota/status",
            {},
            -32601,
            marks=pytest.mark.filterwarnings(
                "ignore:The method quota/status is part of the unstable protocol:UserWarning"
            ),
        ),
    ],
)
async def test_rejected_request_params(agent, name, method, fields, code):
    handler = AsyncMock()
    setattr(agent, name, handler)
    peer, transport = memory_transport_pair()
    async with AgentSideConnection(agent, transport):
        await _initialize_v1(peer)
        await peer.send({"jsonrpc": "2.0", "id": 1, "method": method, **fields})
        response = await asyncio.wait_for(peer.receive(), timeout=2)
        assert response is not None
        assert response["id"] == 1
        assert response["error"]["code"] == code
        handler.assert_not_called()


async def _unexpected_request(method, params, is_notification):
    pytest.fail(f"Unexpected incoming method: {method}")


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_method", [wire_method for _, wire_method, _, _ in REQUESTS])
async def test_unimplemented_requests_report_method_not_found(wire_method):
    peer_transport, agent_transport = memory_transport_pair()
    async with (
        AgentSideConnection(cast(Agent, object()), agent_transport, use_unstable_protocol=True),
        Connection(_unexpected_request, peer_transport) as peer,
    ):
        with pytest.raises(RequestError, check=lambda error: error.code == -32601):
            await asyncio.wait_for(peer.send_request(wire_method, {}), timeout=1)


class PartialAgent(Agent):
    """Inherits every method from the protocol."""


class PartialClient(Client):
    """Inherits every method from the protocol."""


@pytest.mark.asyncio
async def test_inherited_request_stubs_and_optional_terminals():
    agent_transport, client_transport = memory_transport_pair()
    async with (
        AgentSideConnection(PartialAgent(), agent_transport) as agent_side,
        connect_to_agent(PartialClient(), client_transport) as client_side,
    ):
        for call in (
            agent_side.write_text_file(session_id="s", path="/f", content="x"),
            agent_side.ext_method("custom", {}),
            client_side.new_session(cwd="/w"),
            client_side.load_session(cwd="/w", session_id="s"),
            client_side.authenticate(method_id="m"),
            client_side.ext_method("custom", {}),
        ):
            with pytest.raises(RequestError, check=lambda error: error.code == -32601):
                await asyncio.wait_for(call, timeout=1)

        assert await asyncio.wait_for(agent_side.kill_terminal(session_id="s", terminal_id="t"), timeout=1) == (
            schema.KillTerminalResponse()
        )
        assert await asyncio.wait_for(agent_side.release_terminal(session_id="s", terminal_id="t"), timeout=1) == (
            schema.ReleaseTerminalResponse()
        )


@pytest.mark.asyncio
async def test_inherited_stubs_do_not_shadow_legacy_handlers():
    received: list[str] = []
    update_seen = asyncio.Event()

    class LegacyAgent(Agent):
        async def newSession(self, params):
            return schema.NewSessionResponse(session_id=params.cwd)

    class LegacyClient(Client):
        async def sessionUpdate(self, params):
            received.append(params.session_id)
            update_seen.set()

    agent_transport, client_transport = memory_transport_pair()
    async with (
        AgentSideConnection(LegacyAgent(), agent_transport) as agent_side,
        connect_to_agent(LegacyClient(), client_transport) as client_side,
    ):
        with pytest.warns(DeprecationWarning):
            response = await asyncio.wait_for(client_side.new_session(cwd="/w"), timeout=1)
            await agent_side.session_update(
                session_id=response.session_id,
                update=schema.AgentMessageChunk(content=schema.TextContentBlock(text="hi")),
            )
            await asyncio.wait_for(update_seen.wait(), timeout=1)
    assert response.session_id == "/w"
    assert received == ["/w"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("agent_cls", "client_cls"), [(PartialAgent, PartialClient), (object, object)])
async def test_unhandled_notifications_are_ignored(agent_cls, client_cls, caplog):
    agent_transport, client_transport = memory_transport_pair()
    async with (
        AgentSideConnection(cast(Agent, agent_cls()), agent_transport) as agent_side,
        connect_to_agent(cast(Client, client_cls()), client_transport) as client_side,
    ):
        with (
            patch.object(Agent, "ext_notification", autospec=True) as agent_ext_stub,
            patch.object(Client, "ext_notification", autospec=True) as client_ext_stub,
        ):
            # Missing required sessionId proves cancel is skipped before validation.
            await client_side._conn.send_notification("session/cancel", {"bad": 1})
            await client_side.ext_notification("vendor/event", {"ok": True})
            await agent_side.session_update(
                session_id="s",
                update=schema.AgentMessageChunk(content=schema.TextContentBlock(text="hi")),
            )
            await agent_side.ext_notification("vendor/event", {"ok": True})
            with pytest.raises(RequestError, check=lambda error: error.code == -32601):
                await asyncio.wait_for(client_side.authenticate(method_id="m"), timeout=1)
            with pytest.raises(RequestError, check=lambda error: error.code == -32601):
                await asyncio.wait_for(agent_side.ext_method("vendor/ping", {}), timeout=1)
            agent_ext_stub.assert_not_called()
            client_ext_stub.assert_not_called()
    assert not caplog.records


@pytest.mark.asyncio
async def test_delete_session_validation():
    class Handler:
        async def delete_session(self, session_id: str, **kwargs: Any):
            return None

    peer_transport, agent_transport = memory_transport_pair()
    async with (
        AgentSideConnection(cast(Agent, Handler()), agent_transport),
        Connection(_unexpected_request, peer_transport) as peer,
    ):
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await asyncio.wait_for(peer.send_request("session/delete", {}), timeout=1)
        assert await asyncio.wait_for(peer.send_request("session/delete", {"sessionId": "s"}), timeout=1) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "params", "response"),
    [
        ("delete_session", {"session_id": "s"}, schema.DeleteSessionResponse()),
        ("logout", {}, schema.LogoutResponse()),
        ("auth_status", {}, schema.AuthStatusResponse(state="authenticated")),
        (
            "session_options",
            {"cwd": "/w", "additional_directories": ["/x"], "session_id": "s"},
            schema.SessionOptionsResponse(config_options=[]),
        ),
        (
            "set_session_title",
            {"session_id": "s", "title": "t"},
            schema.SetSessionTitleResponse(title="t"),
        ),
    ],
)
async def test_stable_methods_work_without_unstable_flag(connect, agent, name, params, response):
    handler = AsyncMock(return_value=response)

    # Python 3.10 cannot inspect the signature of a bare AsyncMock.
    async def handle(**kwargs):
        return await handler(**kwargs)

    setattr(agent, name, handle)
    _, connection = connect()
    assert await getattr(connection, name)(**params) == response
    handler.assert_awaited_once_with(**params)


@pytest.mark.asyncio
async def test_auth_status_update_reaches_the_client_without_unstable_flag(connect, client):
    received = asyncio.Event()
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> None:
        calls.append(kwargs)
        received.set()

    client.auth_status_update = handler
    agent_side, _ = connect()
    await agent_side.auth_status_update(state="unauthenticated", trace="test")
    await asyncio.wait_for(received.wait(), 2)
    assert calls[0]["state"] == "unauthenticated"
    assert calls[0]["trace"] == "test"


@pytest.mark.asyncio
async def test_quota_status_update_reaches_the_client(connect, client):
    received = asyncio.Event()
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> None:
        calls.append(kwargs)
        received.set()

    client.quota_status_update = handler
    agent_side, _ = connect(use_unstable_protocol=True)
    pool = schema.QuotaPool(
        pool_id="plan",
        label="Plan usage",
        url="https://example.com/usage",
        state="available",
        meters=[
            schema.QuotaMeter(
                meter_id="5h",
                used_percent=42.5,
                resets_at=datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc),
                status="ok",
            )
        ],
    )
    await agent_side.quota_status_update(pools=[pool], trace="test")
    await asyncio.wait_for(received.wait(), 2)
    assert calls[0]["pools"] == [pool]
    assert calls[0]["trace"] == "test"


@pytest.mark.asyncio
async def test_quota_status_requires_unstable_protocol(connect, agent):
    async def quota_status(**kwargs: Any) -> schema.QuotaStatusResponse:
        return schema.QuotaStatusResponse(pools=[])

    agent.quota_status = quota_status
    _, connection = connect(use_unstable_protocol=False)
    with pytest.warns(UserWarning), pytest.raises(RequestError, check=lambda error: error.code == -32601):
        await connection.quota_status()


@pytest.mark.asyncio
async def test_token_usage_and_cumulative_usage_roundtrip(server, agent, client):
    received: list[Any] = []
    done = asyncio.Event()

    async def session_update(session_id: str, update: Any, **kwargs: Any) -> None:
        received.append((session_id, update))
        if len(received) == 4:
            done.set()

    client.session_update = session_update
    events = []
    async with (
        AgentSideConnection(
            agent, server.server_writer, server.server_reader, use_unstable_protocol=True, observers=[events.append]
        ) as agent_side,
        connect_to_agent(client, server.client_writer, server.client_reader, use_unstable_protocol=True) as connection,
    ):
        await connection.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=schema.ClientCapabilities(
                session=schema.ClientSessionCapabilities(token_usage=schema.TokenUsageCapabilities())
            ),
        )
        init = next(event.message for event in events if event.message.get("method") == "initialize")
        assert init["params"]["clientCapabilities"]["session"]["tokenUsage"] == {}

        token_update = schema.SessionUpdateTokenUsage(
            usage=schema.Usage(total_tokens=42),
            model="claude-sonnet-4-6",
        )
        usage_with_total = schema.UsageUpdate(
            used=100,
            size=1000,
            cumulative_usage=schema.CumulativeUsage(
                total_tokens=250,
                input_tokens=200,
                output_tokens=50,
                models=[schema.ModelUsage(model="claude-sonnet-4-6", usage=schema.Usage(total_tokens=250))],
            ),
        )
        usage_unchanged = schema.UsageUpdate(used=120, size=1000)
        usage_cleared = schema.UsageUpdate(used=0, size=1000, cumulative_usage=None)

        await agent_side.session_update(session_id="s", update=token_update)
        await agent_side.session_update(session_id="s", update=usage_with_total)
        await agent_side.session_update(session_id="s", update=usage_unchanged)
        await agent_side.session_update(session_id="s", update=usage_cleared)
        await asyncio.wait_for(done.wait(), 2)

    assert received == [
        ("s", token_update),
        ("s", usage_with_total),
        ("s", usage_unchanged),
        ("s", usage_cleared),
    ]
    assert "cumulative_usage" not in received[2][1].model_fields_set
    assert "cumulative_usage" in received[3][1].model_fields_set
    wire_updates = [
        event.message["params"]["update"] for event in events if event.message.get("method") == "session/update"
    ]
    assert "cumulativeUsage" not in wire_updates[2]
    assert wire_updates[3]["cumulativeUsage"] is None


def test_quota_and_overloaded_request_error_helpers() -> None:
    not_found_err = RequestError.session_not_found("sess-1")
    assert not_found_err.code == -32002
    assert not_found_err.data == {"sessionId": "sess-1"}

    quota_err = RequestError.quota_exceeded({"poolId": "plan", "meterId": "5h"})
    assert quota_err.code == -32003
    assert quota_err.data == {"poolId": "plan", "meterId": "5h"}

    overloaded_err = RequestError.overloaded({"retryAfter": 5})
    assert overloaded_err.code == -32004
    assert overloaded_err.data == {"retryAfter": 5}

"""Exercise v1 methods added after the original session/terminal API."""

import asyncio
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from acp import connect_to_agent, schema
from acp._transport import memory_transport_pair
from acp.agent.connection import AgentSideConnection
from acp.connection import Connection
from acp.exceptions import RequestError
from acp.interfaces import Agent, Client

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
]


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
@pytest.mark.parametrize(
    ("caller", "name", "params"),
    [
        ("agent", "write_text_file", {"session_id": "s", "path": "/f", "content": "x"}),
        ("agent", "ext_method", {"method": "custom", "params": {}}),
        ("client", "new_session", {"cwd": "/w"}),
        ("client", "load_session", {"cwd": "/w", "session_id": "s"}),
        ("client", "authenticate", {"method_id": "m"}),
        ("client", "ext_method", {"method": "custom", "params": {}}),
    ],
)
async def test_inherited_request_stubs_report_method_not_found(caller, name, params):
    agent_transport, client_transport = memory_transport_pair()
    async with (
        AgentSideConnection(PartialAgent(), agent_transport) as agent_side,
        connect_to_agent(PartialClient(), client_transport) as client_side,
    ):
        connection = agent_side if caller == "agent" else client_side
        with pytest.raises(RequestError, check=lambda error: error.code == -32601):
            await asyncio.wait_for(getattr(connection, name)(**params), timeout=1)


@pytest.mark.asyncio
async def test_inherited_request_stub_does_not_shadow_a_legacy_handler():
    class LegacyAgent(Agent):
        async def newSession(self, params):
            return schema.NewSessionResponse(session_id=params.cwd)

    agent_transport, client_transport = memory_transport_pair()
    async with (
        AgentSideConnection(LegacyAgent(), agent_transport),
        connect_to_agent(PartialClient(), client_transport) as client_side,
    ):
        with pytest.warns(DeprecationWarning):
            response = await asyncio.wait_for(client_side.new_session(cwd="/w"), timeout=1)
    assert response.session_id == "/w"


@pytest.mark.asyncio
async def test_inherited_cancel_stub_ignores_the_notification(caplog):
    agent_transport, client_transport = memory_transport_pair()
    async with (
        AgentSideConnection(PartialAgent(), agent_transport),
        connect_to_agent(PartialClient(), client_transport) as client_side,
    ):
        await client_side.cancel(session_id="s")
        with pytest.raises(RequestError):
            await asyncio.wait_for(client_side.authenticate(method_id="m"), timeout=1)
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
async def test_auth_status_update_reaches_the_client(connect, client):
    received = asyncio.Event()
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> None:
        calls.append(kwargs)
        received.set()

    client.auth_status_update = handler
    agent_side, _ = connect(use_unstable_protocol=True)
    await agent_side.auth_status_update(state="unauthenticated", trace="test")
    await asyncio.wait_for(received.wait(), 2)
    assert calls[0]["state"] == "unauthenticated"
    assert calls[0]["trace"] == "test"

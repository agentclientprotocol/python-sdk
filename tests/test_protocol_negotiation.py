from __future__ import annotations

import asyncio
from typing import Any

import pytest

import acp
from acp._transport import memory_transport_pair
from acp.connection import Connection, StreamDirection, StreamEvent
from acp.exceptions import RequestError
from acp.experimental import AgentProtocolRouter, v2
from acp.experimental.v2.meta import AGENT_METHODS


class Client:
    pass


class V1Client(acp.Client):
    pass


class V1Agent:
    def __init__(self) -> None:
        self.initialize_calls = 0
        self.client_name: str | None = None
        self.client_capabilities: acp.schema.ClientCapabilities | None = None

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: acp.schema.ClientCapabilities | None = None,
        client_info: acp.schema.Implementation | None = None,
        **kwargs: Any,
    ) -> acp.InitializeResponse:
        self.initialize_calls += 1
        self.client_name = client_info.name if client_info is not None else None
        self.client_capabilities = client_capabilities
        return acp.InitializeResponse(protocol_version=protocol_version)


class V2Agent:
    def __init__(self) -> None:
        self.initialize_calls = 0

    async def initialize(
        self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
    ) -> v2.schema.InitializeResponse:
        self.initialize_calls += 1
        return v2.schema.InitializeResponse(
            protocol_version=v2.PROTOCOL_VERSION,
            info=v2.schema.Implementation(name="v2-agent", version="1.0.0"),
        )


class UpdateClient:
    def __init__(self) -> None:
        self.updates: asyncio.Queue[v2.schema.UpdateSessionNotification] = asyncio.Queue()

    async def session_update(
        self,
        session_id: str,
        update: v2.schema.UserMessageChunk
        | v2.schema.UserMessageUpdate
        | v2.schema.AgentMessageChunk
        | v2.schema.AgentMessageUpdate
        | v2.schema.AgentThoughtChunk
        | v2.schema.AgentThoughtUpdate
        | v2.schema.ToolCallContentChunkUpdate
        | v2.schema.SessionToolCallUpdate
        | v2.schema.SessionTerminalUpdate
        | v2.schema.SessionTerminalOutputChunk
        | v2.schema.SessionPlanUpdate
        | v2.schema.SessionPlanRemovedUpdate
        | v2.schema.AvailableCommandsUpdate
        | v2.schema.ConfigOptionUpdate
        | v2.schema.SessionInfoUpdate
        | v2.schema.UsageUpdate
        | v2.schema.SessionNotice
        | v2.schema.SessionCompactionUpdate
        | v2.schema.SessionCompactionSummaryChunk
        | v2.schema.OtherSessionUpdate
        | v2.schema.RunningSessionStateUpdate
        | v2.schema.IdleSessionStateUpdate
        | v2.schema.RequiresActionSessionStateUpdate
        | v2.schema.OtherSessionStateUpdate,
        **kwargs: Any,
    ) -> None:
        notification = v2.schema.UpdateSessionNotification(session_id=session_id, update=update, **kwargs)
        await self.updates.put(notification)


class RoutedV2Agent(V2Agent):
    def __init__(self, connection: v2.AgentSideConnection) -> None:
        super().__init__()
        self.connection = connection

    async def prompt(
        self,
        session_id: str,
        prompt: list[
            v2.schema.TextContentBlock
            | v2.schema.ImageContentBlock
            | v2.schema.AudioContentBlock
            | v2.schema.ResourceContentBlock
            | v2.schema.EmbeddedResourceContentBlock
            | v2.schema.SkillContentBlock
            | v2.schema.OtherContentBlock
        ],
        **kwargs: Any,
    ) -> v2.schema.PromptResponse:
        request = v2.schema.PromptRequest(session_id=session_id, prompt=prompt, **kwargs)
        await self.connection.session_update(session_id=request.session_id, update=v2.schema.IdleSessionStateUpdate())
        return v2.schema.PromptResponse(message_id="user-message-1")


def v2_initialize() -> v2.schema.InitializeRequest:
    return v2.schema.InitializeRequest(
        protocol_version=v2.PROTOCOL_VERSION,
        info=v2.schema.Implementation(name="v2-client", version="2.0.0"),
    )


@pytest.mark.asyncio
async def test_agent_protocol_router_selects_v2() -> None:
    client_transport, agent_transport = memory_transport_pair()
    v1_agent = V1Agent()
    v2_agent = V2Agent()
    wire: list[StreamEvent] = []
    agent_connection = AgentProtocolRouter(v1=lambda _: v1_agent, v2=lambda _: v2_agent).connect(agent_transport)
    client_connection = v2.ClientSideConnection(Client(), client_transport, observers=[wire.append])

    try:
        initialized = await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="v2-client", version="1.0.0")
        )

        assert initialized.info.name == "v2-agent"
        assert v1_agent.initialize_calls == 0
        assert v2_agent.initialize_calls == 1
        assert _initialize_count(wire) == 1
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_agent_protocol_router_selects_v1() -> None:
    client_transport, agent_transport = memory_transport_pair()
    v1_agent = V1Agent()
    v2_agent = V2Agent()
    wire: list[StreamEvent] = []
    agent_connection = AgentProtocolRouter(v1=lambda _: v1_agent, v2=lambda _: v2_agent).connect(agent_transport)
    client_connection = acp.connect_to_agent(V1Client(), client_transport, observers=[wire.append])

    try:
        initialized = await client_connection.initialize(
            protocol_version=acp.PROTOCOL_VERSION,
            client_info=acp.schema.Implementation(name="v1-client", version="1.0.0"),
        )

        assert initialized.protocol_version == acp.PROTOCOL_VERSION
        assert v1_agent.initialize_calls == 1
        assert v1_agent.client_name == "v1-client"
        assert v2_agent.initialize_calls == 0
        assert _initialize_count(wire) == 1
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_agent_protocol_router_normalizes_v2_initialize_for_v1() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent = V1Agent()
    wire: list[StreamEvent] = []
    agent_connection = AgentProtocolRouter(v1=lambda _: agent).connect(agent_transport)

    async def ignore_incoming(method: str, params: Any, is_notification: bool) -> None:
        pass

    client_connection = Connection(ignore_incoming, client_transport, observers=[wire.append])

    try:
        response = await client_connection.send_request(
            AGENT_METHODS["initialize"],
            {
                **v2_initialize().model_dump(mode="json", by_alias=True, exclude_none=True),
                "capabilities": {"auth": {"terminal": {}}},
            },
        )

        assert response["protocolVersion"] == acp.PROTOCOL_VERSION
        assert agent.initialize_calls == 1
        assert agent.client_name == "v2-client"
        assert agent.client_capabilities is not None
        assert agent.client_capabilities.auth is not None
        assert agent.client_capabilities.auth.terminal is True
        assert _initialize_count(wire) == 1
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("offered_version", [2, 3])
async def test_agent_protocol_router_allows_downgrade_and_rejects_upgrade(offered_version: int) -> None:
    created_v1: list[V1Agent] = []
    created_v2: list[RoutedV2Agent] = []

    def create_v1(connection: Any) -> Any:
        agent = V1Agent()
        created_v1.append(agent)
        return agent

    def create_v2(connection: v2.AgentSideConnection) -> V2Agent:
        agent = RoutedV2Agent(connection)
        created_v2.append(agent)
        return agent

    async def ignore_incoming(method: str, params: Any, is_notification: bool) -> None:
        pass

    peer_transport, agent_transport = memory_transport_pair()
    router = AgentProtocolRouter(v1=create_v1, v2=create_v2)
    v2_params = v2_initialize().model_dump(mode="json", by_alias=True)
    async with router.connect(agent_transport), Connection(ignore_incoming, peer_transport) as peer:
        response = await asyncio.wait_for(
            peer.send_request("initialize", {**v2_params, "protocolVersion": offered_version}), timeout=2
        )
        assert response["protocolVersion"] == 2
        response = await asyncio.wait_for(peer.send_request("initialize", v2_params), timeout=2)
        assert response["protocolVersion"] == 2
        response = await asyncio.wait_for(peer.send_request("initialize", {"protocolVersion": 1}), timeout=2)
        assert response["protocolVersion"] == 1
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await created_v2[0].connection.ext_notification("vendor/event")
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await asyncio.wait_for(created_v2[0].connection.ext_method("vendor/do"), timeout=2)
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await asyncio.wait_for(peer.send_request("initialize", v2_params), timeout=2)

    assert [agent.initialize_calls for agent in created_v1] == [1]
    assert [agent.initialize_calls for agent in created_v2] == [2]


@pytest.mark.asyncio
async def test_agent_protocol_router_reuses_v2_agent_after_failed_initialize() -> None:
    class RetryingAgent(V2Agent):
        def __init__(self) -> None:
            super().__init__()
            self.connect_calls = 0

        def on_connect(self, connection: v2.AgentSideConnection) -> None:
            self.connect_calls += 1

        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            response = await super().initialize(protocol_version, info, **kwargs)
            if self.initialize_calls == 1:
                raise RequestError.invalid_params()
            return response

    created: list[RetryingAgent] = []

    def create_agent(connection: v2.AgentSideConnection) -> RetryingAgent:
        agent = RetryingAgent()
        created.append(agent)
        return agent

    peer_transport, agent_transport = memory_transport_pair()
    router = AgentProtocolRouter(v2=create_agent)
    request = v2_initialize()
    async with router.connect(agent_transport), v2.ClientSideConnection(Client(), peer_transport) as peer:
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await asyncio.wait_for(peer.initialize(request.protocol_version, request.info), timeout=2)
        response = await asyncio.wait_for(peer.initialize(request.protocol_version, request.info), timeout=2)
        assert response.protocol_version == v2.PROTOCOL_VERSION

    assert [(agent.connect_calls, agent.initialize_calls) for agent in created] == [(1, 2)]


@pytest.mark.asyncio
async def test_agent_protocol_router_keeps_v2_active_after_failed_downgrade() -> None:
    class RejectingAgent(V1Agent):
        async def initialize(
            self,
            protocol_version: int,
            client_capabilities: acp.schema.ClientCapabilities | None = None,
            client_info: acp.schema.Implementation | None = None,
            **kwargs: Any,
        ) -> acp.InitializeResponse:
            raise RequestError.invalid_params()

    created: list[RoutedV2Agent] = []

    def create_agent(connection: v2.AgentSideConnection) -> RoutedV2Agent:
        agent = RoutedV2Agent(connection)
        created.append(agent)
        return agent

    async def echo(method: str, params: Any, is_notification: bool) -> Any:
        return params

    peer_transport, agent_transport = memory_transport_pair()
    router = AgentProtocolRouter(v1=lambda _: RejectingAgent(), v2=create_agent)
    params = v2_initialize().model_dump(mode="json", by_alias=True)
    async with router.connect(agent_transport), Connection(echo, peer_transport) as peer:
        await asyncio.wait_for(peer.send_request("initialize", params), timeout=2)
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await asyncio.wait_for(peer.send_request("initialize", {"protocolVersion": 1}), timeout=2)
        result = await asyncio.wait_for(created[0].connection.ext_method("vendor/echo", {"x": 1}), timeout=2)
        assert result == {"x": 1}
        response = await asyncio.wait_for(
            peer.send_request("session/prompt", {"sessionId": "s", "prompt": [{"type": "text", "text": "hi"}]}),
            timeout=2,
        )
        assert response["messageId"] == "user-message-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("via_router", [False, True])
async def test_non_initialize_messages_are_guarded_while_first_initialize_is_pending(via_router: bool) -> None:
    started = asyncio.Event()
    finish = asyncio.Event()
    notifications = []

    class PendingAgent(V2Agent):
        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            started.set()
            await finish.wait()
            return await super().initialize(protocol_version, info, **kwargs)

        async def ext_notification(self, method: str, params: Any) -> None:
            notifications.append(method)

    peer, agent_transport = memory_transport_pair()
    agent = PendingAgent()
    connection = (
        AgentProtocolRouter(v2=lambda _: agent).connect(agent_transport)
        if via_router
        else v2.AgentSideConnection(agent, agent_transport)
    )
    async with connection:
        await peer.send({"jsonrpc": "2.0", "method": "_vendor/before"})
        await peer.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": v2_initialize().model_dump(mode="json", by_alias=True),
        })
        await asyncio.wait_for(started.wait(), timeout=2)
        await peer.send({"jsonrpc": "2.0", "method": "_vendor/pending"})
        await peer.send({"jsonrpc": "2.0", "id": 2, "method": "_vendor/do"})
        response = await asyncio.wait_for(peer.receive(), timeout=2)
        assert response["id"] == 2
        assert response["error"]["code"] == -32600
        finish.set()
        response = await asyncio.wait_for(peer.receive(), timeout=2)
        assert response["id"] == 1
        assert response["result"]["protocolVersion"] == v2.PROTOCOL_VERSION
        assert notifications == []


@pytest.mark.asyncio
async def test_agent_protocol_router_isolates_connections() -> None:
    agents: list[RoutedV2Agent] = []

    def create_agent(connection: v2.AgentSideConnection) -> RoutedV2Agent:
        agent = RoutedV2Agent(connection)
        agents.append(agent)
        return agent

    router = AgentProtocolRouter(v2=create_agent)
    client_1_transport, agent_1_transport = memory_transport_pair()
    client_2_transport, agent_2_transport = memory_transport_pair()
    client_1 = UpdateClient()
    client_2 = UpdateClient()
    agent_connection_1 = router.connect(agent_1_transport)
    agent_connection_2 = router.connect(agent_2_transport)
    client_connection_1 = v2.ClientSideConnection(client_1, client_1_transport)
    client_connection_2 = v2.ClientSideConnection(client_2, client_2_transport)

    try:
        await client_connection_1.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="v2-client", version="1.0.0")
        )
        await client_connection_2.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="v2-client", version="1.0.0")
        )
        await client_connection_1.prompt(session_id="session-1", prompt=[v2.schema.TextContentBlock(text="hello")])

        update = await asyncio.wait_for(client_1.updates.get(), timeout=1)
        assert update.session_id == "session-1"
        assert client_2.updates.empty()
        assert len(agents) == 2
        assert agents[0] is not agents[1]
    finally:
        await client_connection_1.close()
        await client_connection_2.close()
        await agent_connection_1.close()
        await agent_connection_2.close()


def _initialize_count(events: list[StreamEvent]) -> int:
    return sum(
        event.direction == StreamDirection.OUTGOING and event.message.get("method") == "initialize" for event in events
    )

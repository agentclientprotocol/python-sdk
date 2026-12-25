from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from acp._transport import memory_transport_pair
from acp.connection import StreamDirection, StreamEvent
from acp.exceptions import RequestError
from acp.experimental import AgentProtocolRouter, v2


class Client:
    pass


class SessionClient:
    def __init__(self) -> None:
        self.updates: asyncio.Queue[v2.schema.UpdateSessionNotification] = asyncio.Queue()

    async def session_update(
        self,
        session_id: str,
        update: v2.schema.SessionUpdate,
        **kwargs: Any,
    ) -> None:
        notification = v2.schema.UpdateSessionNotification(session_id=session_id, update=update, **kwargs)
        await self.updates.put(notification)


class Agent:
    def __init__(self, *, response_version: int = v2.PROTOCOL_VERSION) -> None:
        self.response_version = response_version
        self.initialize_calls = 0
        self.client_name: str | None = None

    async def initialize(
        self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
    ) -> v2.schema.InitializeResponse:
        self.initialize_calls += 1
        self.client_name = info.name
        return v2.schema.InitializeResponse(
            protocol_version=self.response_version,
            info=v2.schema.Implementation(name="test-agent", version="1.0.0"),
            capabilities=v2.schema.AgentCapabilities(session=v2.schema.SessionCapabilities()),
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> v2.schema.NewSessionResponse:
        request = v2.schema.NewSessionRequest(cwd=cwd, **kwargs)
        return v2.schema.NewSessionResponse(session_id=f"session:{request.cwd}")


class CallableAgent(Agent):
    def __call__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("an agent object must not be treated as a factory")


class SessionAgent(Agent):
    def __init__(self, *, echo_before_response: bool) -> None:
        super().__init__()
        self.echo_before_response = echo_before_response
        self.idempotency_key: str | None = None

    def on_connect(self, connection: v2.AgentSideConnection) -> None:
        self.connection = connection

    async def new_session(self, cwd: str, **kwargs: Any) -> v2.schema.NewSessionResponse:
        request = v2.schema.NewSessionRequest(cwd=cwd, **kwargs)
        response = await super().new_session(cwd=request.cwd)
        await self.connection.session_update(session_id=response.session_id, update=v2.schema.IdleSessionStateUpdate())
        return response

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
        self.idempotency_key = request.idempotency_key
        await self.connection.session_update(
            session_id=request.session_id, update=v2.schema.RunningSessionStateUpdate()
        )
        if self.echo_before_response:
            await self.echo_prompt(request)
        return v2.schema.PromptResponse(message_id="user-message-1")

    async def echo_prompt(self, request: v2.schema.PromptRequest) -> None:
        await self.connection.session_update(
            session_id=request.session_id,
            update=v2.schema.UserMessageUpdate(message_id="user-message-1", content=request.prompt),
        )


class ExtensionClient(v2.Client):
    def __init__(self) -> None:
        self.notifications: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def on_connect(self, conn: v2.ClientSideConnection) -> None:
        self.connection = conn

    async def ext_method(self, method: str, params: Any) -> Any:
        return {"method": method, "params": params}

    async def ext_notification(self, method: str, params: Any) -> None:
        await self.notifications.put((method, params))


class ExtensionAgent(v2.Agent):
    def __init__(self) -> None:
        self.notifications: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def on_connect(self, conn: v2.AgentSideConnection) -> None:
        self.connection = conn

    async def initialize(
        self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
    ) -> v2.schema.InitializeResponse:
        return v2.schema.InitializeResponse(
            protocol_version=v2.PROTOCOL_VERSION,
            info=v2.schema.Implementation(name="extension-agent", version="1.0.0"),
        )

    async def ext_method(self, method: str, params: Any) -> Any:
        return {"method": method, "params": params}

    async def ext_notification(self, method: str, params: Any) -> None:
        await self.notifications.put((method, params))

    async def cancel_session(self, session_id: str, **kwargs: Any) -> None:
        notification = v2.schema.CancelSessionNotification(session_id=session_id, **kwargs)
        await self.notifications.put(("cancel", notification))

    async def notify_mcp(self, server_id: str, request_id: str, method: str, **kwargs: Any) -> None:
        notification = v2.schema.MessageMcpNotification(
            server_id=server_id, request_id=request_id, method=method, **kwargs
        )
        await self.notifications.put(("mcp", notification))


def initialize_request(protocol_version: int = v2.PROTOCOL_VERSION) -> v2.schema.InitializeRequest:
    return v2.schema.InitializeRequest(
        protocol_version=protocol_version,
        info=v2.schema.Implementation(name="test-client", version="1.0.0"),
    )


@pytest.mark.asyncio
async def test_v2_resume_replay_transcript_golden() -> None:
    unsupported_cursor = v2.schema.OtherReplayFrom.model_validate({"type": "_cursor", "after": "u1"})

    class ReplayAgent(Agent):
        def on_connect(self, connection: v2.AgentSideConnection) -> None:
            self.connection = connection

        async def resume_session(
            self,
            session_id: str,
            cwd: str,
            replay_from: v2.schema.ReplayFromStartVariant | v2.schema.OtherReplayFrom | None = None,
            **kwargs: Any,
        ) -> v2.schema.ResumeSessionResponse:
            assert cwd == "/work"
            if isinstance(replay_from, v2.schema.OtherReplayFrom):
                assert replay_from == unsupported_cursor
                raise RequestError.invalid_params()

            if isinstance(replay_from, v2.schema.ReplayFromStartVariant):
                if session_id == "s1":
                    await self.connection.session_update(
                        session_id=session_id,
                        update=v2.schema.UserMessageUpdate(
                            message_id="u1", content=[v2.schema.TextContentBlock(text="Parse the input")]
                        ),
                    )
                    await self.connection.session_update(
                        session_id=session_id,
                        update=v2.schema.SessionSubagentUpdate(session_id="child", title="Parser"),
                    )
                    await self.connection.session_update(
                        session_id="child",
                        update=v2.schema.SessionMessageUpdate(
                            message_id="m1", sender_session_id=session_id, recipient_session_id="child"
                        ),
                    )
                    await self.connection.session_update(session_id="child", update=v2.schema.SessionReplayComplete())
                await self.connection.session_update(session_id=session_id, update=v2.schema.SessionReplayComplete())

            await self.connection.session_update(session_id=session_id, update=v2.schema.IdleSessionStateUpdate())
            return v2.schema.ResumeSessionResponse()

    wire: list[dict[str, Any]] = []

    def observe(event: StreamEvent) -> None:
        if event.direction == StreamDirection.INCOMING and event.message.get("method") == "session/update":
            wire.append(event.message)

    fixture = Path(__file__).parent / "golden" / "v2" / "resume_replay_transcript.json"
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(ReplayAgent(), agent_transport),
        v2.ClientSideConnection(SessionClient(), client_transport, observers=[observe]) as client,
    ):
        await client.initialize(v2.PROTOCOL_VERSION, initialize_request().info)

        for session_id in ("s1", "empty"):
            await client.resume_session(
                session_id=session_id, cwd="/work", replay_from=v2.schema.ReplayFromStartVariant()
            )
            assert wire == expected[session_id]
            wire.clear()

        await client.resume_session(session_id="plain", cwd="/work")
        assert wire == expected["plain"]
        wire.clear()

        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await client.resume_session(session_id="rejected", cwd="/work", replay_from=unsupported_cursor)
        assert wire == expected["rejected"]


@pytest.mark.asyncio
async def test_v2_runtime_initializes_and_routes_generated_models() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent = Agent()
    agent_connection = v2.AgentSideConnection(agent, agent_transport)
    client_connection = v2.ClientSideConnection(Client(), client_transport)

    try:
        initialized = await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        session = await client_connection.new_session(cwd="/workspace")

        assert initialized.protocol_version == v2.PROTOCOL_VERSION
        assert session.session_id == "session:/workspace"
        assert agent.initialize_calls == 1
        assert agent.client_name == "test-client"
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_fork_session_forwards_schema_fields() -> None:
    class ForkAgent(Agent):
        async def fork_session(self, **kwargs: Any) -> v2.schema.ForkSessionResponse:
            request = v2.schema.ForkSessionRequest(**kwargs)
            assert request.additional_directories == ["/extra"]
            assert request.mcp_servers == []
            assert request.cursor_id == "cursor-1"
            assert request.config_options == [v2.schema.InitialIdConfigOption(config_id="model", value="small")]
            return v2.schema.ForkSessionResponse(session_id="forked")

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(ForkAgent(), agent_transport),
        v2.ClientSideConnection(Client(), client_transport) as connection,
    ):
        await connection.initialize(v2.PROTOCOL_VERSION, initialize_request().info)
        response = await connection.fork_session(
            "original",
            "/workspace",
            "cursor-1",
            ["/extra"],
            [],
            config_options=[v2.schema.InitialIdConfigOption(config_id="model", value="small")],
        )
        assert response.session_id == "forked"


@pytest.mark.asyncio
async def test_v2_runtime_rejects_calls_before_initialize() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent_connection = v2.AgentSideConnection(Agent(), agent_transport)
    client_connection = v2.ClientSideConnection(Client(), client_transport)

    try:
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await client_connection.new_session(cwd="/workspace")
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_callable_agent_is_not_treated_as_a_factory() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent = CallableAgent()
    agent_connection = v2.AgentSideConnection(agent, agent_transport)
    client_connection = v2.ClientSideConnection(Client(), client_transport)

    try:
        initialized = await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )

        assert initialized.protocol_version == v2.PROTOCOL_VERSION
        assert agent.initialize_calls == 1
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_v2_runtime_rejects_a_different_protocol_version() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent = Agent()
    agent_connection = v2.AgentSideConnection(agent, agent_transport)
    client_connection = v2.ClientSideConnection(Client(), client_transport)

    try:
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await client_connection.initialize(
                protocol_version=1, info=v2.schema.Implementation(name="test-client", version="1.0.0")
            )
        assert agent.initialize_calls == 0
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_v2_runtime_rejects_a_mismatched_initialize_response() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent_connection = v2.AgentSideConnection(Agent(response_version=1), agent_transport)
    client_connection = v2.ClientSideConnection(Client(), client_transport)

    try:
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await client_connection.initialize(
                protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
            )
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_client_can_reinitialize_until_its_first_other_request() -> None:
    client_transport, agent_transport = memory_transport_pair()
    info = initialize_request().info
    async with (
        v2.AgentSideConnection(ExtensionAgent(), agent_transport),
        v2.ClientSideConnection(Client(), client_transport) as client,
    ):
        await client.initialize(v2.PROTOCOL_VERSION, info)
        await client.ext_notification("vendor/event")
        await client.initialize(v2.PROTOCOL_VERSION, info)

        assert await client.ext_method("vendor/do") == {"method": "vendor/do", "params": None}
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await client.initialize(v2.PROTOCOL_VERSION, info)


@pytest.mark.asyncio
async def test_client_keeps_previous_initialization_when_a_repeat_is_rejected() -> None:
    class RejectingAgent(ExtensionAgent):
        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            if info.name == "reject":
                raise RequestError.invalid_params()
            return await super().initialize(protocol_version, info, **kwargs)

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(RejectingAgent(), agent_transport),
        v2.ClientSideConnection(Client(), client_transport) as client,
    ):
        await client.initialize(v2.PROTOCOL_VERSION, initialize_request().info)
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await client.initialize(v2.PROTOCOL_VERSION, v2.schema.Implementation(name="reject", version="1"))
        assert await client.ext_method("vendor/do") == {"method": "vendor/do", "params": None}


@pytest.mark.asyncio
async def test_client_retries_after_first_initialize_is_rejected() -> None:
    peer, client_transport = memory_transport_pair()
    info = initialize_request().info
    async with v2.ClientSideConnection(Client(), client_transport) as client:
        first = asyncio.create_task(client.initialize(v2.PROTOCOL_VERSION, info))
        request = await asyncio.wait_for(peer.receive(), timeout=2)
        waiting = asyncio.create_task(client.ext_notification("vendor/waiting"))
        await asyncio.sleep(0)
        await peer.send({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32602, "message": "Invalid params"}})
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await asyncio.wait_for(first, timeout=2)

        retry = asyncio.create_task(client.initialize(v2.PROTOCOL_VERSION, info))
        request = await asyncio.wait_for(peer.receive(), timeout=2)
        assert request["method"] == "initialize"
        await peer.send({
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {"protocolVersion": v2.PROTOCOL_VERSION, "info": {"name": "raw", "version": "1"}},
        })
        assert (await asyncio.wait_for(retry, timeout=2)).info.name == "raw"
        with pytest.raises(RequestError, check=lambda error: error.code == -32602):
            await asyncio.wait_for(waiting, timeout=2)


@pytest.mark.asyncio
async def test_client_closes_on_incompatible_repeat_initialize_response() -> None:
    peer, client_transport = memory_transport_pair()
    info = initialize_request().info
    async with v2.ClientSideConnection(Client(), client_transport) as client:
        first = asyncio.create_task(client.initialize(v2.PROTOCOL_VERSION, info))
        req1 = await asyncio.wait_for(peer.receive(), timeout=2)
        await peer.send({
            "jsonrpc": "2.0",
            "id": req1["id"],
            "result": {"protocolVersion": v2.PROTOCOL_VERSION, "info": {"name": "raw", "version": "1"}},
        })
        await asyncio.wait_for(first, timeout=2)

        repeat = asyncio.create_task(client.initialize(v2.PROTOCOL_VERSION, info))
        req2 = await asyncio.wait_for(peer.receive(), timeout=2)
        await peer.send({
            "jsonrpc": "2.0",
            "id": req2["id"],
            "result": {"protocolVersion": 1, "info": {"name": "raw", "version": "1"}},
        })
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await asyncio.wait_for(repeat, timeout=2)
        assert await asyncio.wait_for(peer.receive(), timeout=2) is None
        with pytest.raises(RequestError, check=lambda error: error.code == -32600):
            await client.ext_method("vendor/do")


@pytest.mark.asyncio
async def test_agent_cannot_send_during_initialize() -> None:
    class SendingAgent(ExtensionAgent):
        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            with pytest.raises(RequestError, check=lambda error: error.code == -32600):
                await self.connection.ext_method("vendor/do")
            with pytest.raises(RequestError, check=lambda error: error.code == -32600):
                await asyncio.create_task(self.connection.ext_notification("vendor/event"))
            return await super().initialize(protocol_version, info, **kwargs)

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(SendingAgent(), agent_transport),
        v2.ClientSideConnection(ExtensionClient(), client_transport) as client,
    ):
        await asyncio.wait_for(client.initialize(v2.PROTOCOL_VERSION, initialize_request().info), timeout=2)


@pytest.mark.asyncio
async def test_agent_can_send_during_repeat_initialize() -> None:
    repeat_started = asyncio.Event()
    finish_repeat = asyncio.Event()

    class RepeatAgent(ExtensionAgent):
        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            if info.name == "repeat":
                repeat_started.set()
                await finish_repeat.wait()
            return await super().initialize(protocol_version, info, **kwargs)

    agent = RepeatAgent()
    handler = ExtensionClient()
    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(agent, agent_transport) as connection,
        v2.ClientSideConnection(handler, client_transport) as client,
    ):
        await client.initialize(v2.PROTOCOL_VERSION, initialize_request().info)
        repeat = asyncio.create_task(
            client.initialize(v2.PROTOCOL_VERSION, v2.schema.Implementation(name="repeat", version="1"))
        )
        try:
            await asyncio.wait_for(repeat_started.wait(), timeout=2)
            result = await asyncio.wait_for(connection.ext_method("vendor/do"), timeout=2)
            assert result == {"method": "vendor/do", "params": None}
            await connection.ext_notification("vendor/event")
            assert await asyncio.wait_for(handler.notifications.get(), timeout=2) == ("vendor/event", None)
        finally:
            finish_repeat.set()
            await asyncio.wait_for(repeat, timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("echo_before_response", [True, False])
async def test_session_updates_are_delivered_independently_from_prompt(echo_before_response: bool) -> None:
    client_transport, agent_transport = memory_transport_pair()
    client = SessionClient()
    agent = SessionAgent(echo_before_response=echo_before_response)
    agent_connection = v2.AgentSideConnection(agent, agent_transport)
    client_connection = v2.ClientSideConnection(client, client_transport)

    try:
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        session = await client_connection.new_session(cwd="/workspace")
        request = v2.schema.PromptRequest(
            session_id=session.session_id,
            prompt=[v2.schema.TextContentBlock(text="hello")],
            idempotency_key="retry-key",
        )
        response = await client_connection.prompt(
            session_id=request.session_id, prompt=request.prompt, idempotency_key=request.idempotency_key
        )
        assert agent.idempotency_key == request.idempotency_key
        if not echo_before_response:
            await agent.echo_prompt(request)
        # Completion is independent traffic, sent after prompt acceptance.
        await agent_connection.session_update(
            session_id=session.session_id, update=v2.schema.IdleSessionStateUpdate(stop_reason="end_turn")
        )

        ready = await asyncio.wait_for(client.updates.get(), timeout=1)
        running = await asyncio.wait_for(client.updates.get(), timeout=1)
        echoed = await asyncio.wait_for(client.updates.get(), timeout=1)
        stopped = await asyncio.wait_for(client.updates.get(), timeout=1)

        assert isinstance(ready.update, v2.schema.IdleSessionStateUpdate)
        assert isinstance(running.update, v2.schema.RunningSessionStateUpdate)
        assert isinstance(echoed.update, v2.schema.UserMessageUpdate)
        assert echoed.update.message_id == response.message_id == "user-message-1"
        assert echoed.update.content == request.prompt
        assert isinstance(stopped.update, v2.schema.IdleSessionStateUpdate)
        assert stopped.update.stop_reason == "end_turn"
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "update",
    [
        v2.schema.SessionNotice(
            severity="warning",
            title="Context is nearly full",
            description="Start a new session soon.",
            field_meta={"source": "context-monitor"},
        ),
        v2.schema.SessionCompactionUpdate(compaction_id="compact-1", status="in_progress"),
        v2.schema.SessionCompactionSummaryChunk(
            compaction_id="compact-1",
            content=v2.schema.TextContentBlock(text="Summary"),
        ),
    ],
)
async def test_notice_and_compaction_updates_reach_client(update) -> None:
    client_transport, agent_transport = memory_transport_pair()
    client = SessionClient()
    async with (
        v2.AgentSideConnection(Agent(), agent_transport) as agent_connection,
        v2.ClientSideConnection(client, client_transport) as client_connection,
    ):
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        await agent_connection.session_update(session_id="session-1", update=update)
        received = await asyncio.wait_for(client.updates.get(), timeout=1)
        assert received.session_id == "session-1"
        assert received.update == update


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "updates",
    [
        [
            v2.schema.SessionToolCallUpdate(tool_call_id="tool-1", name="read_file"),
            v2.schema.SessionToolCallUpdate(tool_call_id="tool-1"),
            v2.schema.SessionToolCallUpdate(tool_call_id="tool-1", name=None, field_meta=None),
        ],
        [
            v2.schema.SessionTerminalUpdate(terminal_id="term-1", command="ls"),
            v2.schema.SessionTerminalUpdate(terminal_id="term-1"),
            v2.schema.SessionTerminalUpdate(terminal_id="term-1", command=None, field_meta=None),
        ],
    ],
)
async def test_session_patches_preserve_omitted_and_cleared_fields(updates) -> None:
    client_transport, agent_transport = memory_transport_pair()
    client = SessionClient()
    async with (
        v2.AgentSideConnection(Agent(), agent_transport) as agent_connection,
        v2.ClientSideConnection(client, client_transport) as client_connection,
    ):
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        for update in updates:
            await agent_connection.session_update(session_id="session-1", update=update)
            received = await asyncio.wait_for(client.updates.get(), timeout=1)
            assert received.update.model_dump(by_alias=True, exclude_unset=True) == update.model_dump(
                by_alias=True, exclude_unset=True
            )


def test_v2_public_entry_point_is_explicit() -> None:
    exported: dict[str, Any] = {name: getattr(v2, name) for name in v2.__all__}

    assert exported["PROTOCOL_VERSION"] == 2
    assert exported["schema"] is v2.schema
    assert set(exported) == {
        "Agent",
        "Client",
        "AgentSideConnection",
        "ClientSideConnection",
        "PROTOCOL_VERSION",
        "WIRE_VALIDATION_CONTEXT",
        "connect_to_agent",
        "run_agent",
        "schema",
    }
    assert "InitializeRequest" not in v2.__all__


@pytest.mark.asyncio
async def test_extension_names_are_prefixed_only_on_the_wire() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent = ExtensionAgent()
    client = ExtensionClient()
    agent_connection = v2.AgentSideConnection(agent, agent_transport)
    wire: list[StreamEvent] = []
    client_connection = v2.ClientSideConnection(client, client_transport, observers=[wire.append])

    try:
        assert agent.connection is agent_connection
        assert client.connection is client_connection
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )

        assert await client_connection.ext_method("vendor/do", {"value": 1}) == {
            "method": "vendor/do",
            "params": {"value": 1},
        }
        assert await agent_connection.ext_method("vendor/read", {"value": 2}) == {
            "method": "vendor/read",
            "params": {"value": 2},
        }
        await client_connection.ext_notification("vendor/event", {"value": 1})
        await agent_connection.ext_notification("vendor/event", {"value": 2})
        assert await asyncio.wait_for(agent.notifications.get(), timeout=1) == ("vendor/event", {"value": 1})
        assert await asyncio.wait_for(client.notifications.get(), timeout=1) == ("vendor/event", {"value": 2})
        assert [(event.direction, event.message["method"]) for event in wire if "method" in event.message] == [
            (StreamDirection.OUTGOING, "initialize"),
            (StreamDirection.OUTGOING, "_vendor/do"),
            (StreamDirection.INCOMING, "_vendor/read"),
            (StreamDirection.OUTGOING, "_vendor/event"),
            (StreamDirection.INCOMING, "_vendor/event"),
        ]

        await client_connection.cancel_session(session_id="session-1")
        await client_connection.notify_mcp(server_id="mcp-1", request_id="r", method="notifications/progress")

        cancel_kind, cancel = await asyncio.wait_for(agent.notifications.get(), timeout=1)
        mcp_kind, mcp = await asyncio.wait_for(agent.notifications.get(), timeout=1)
        assert (cancel_kind, cancel.session_id) == ("cancel", "session-1")
        assert (mcp_kind, mcp.server_id) == ("mcp", "mcp-1")
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_inherited_extension_hooks_are_unimplemented() -> None:
    class StubAgent(v2.Agent):
        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            return v2.schema.InitializeResponse(protocol_version=protocol_version, info=info)

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(StubAgent(), agent_transport),
        v2.ClientSideConnection(Client(), client_transport) as client_connection,
    ):
        request = initialize_request()
        await client_connection.initialize(protocol_version=request.protocol_version, info=request.info)

        with patch.object(v2.Agent, "ext_notification", autospec=True) as notification:
            await client_connection.ext_notification("vendor/event")
            with pytest.raises(RequestError, check=lambda error: error.code == -32601):
                await client_connection.ext_method("vendor/ping")
            notification.assert_not_called()


@pytest.mark.asyncio
async def test_unhandled_notifications_are_ignored(caplog: pytest.LogCaptureFixture) -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent_connection = v2.AgentSideConnection(Agent(), agent_transport)
    client_connection = v2.ClientSideConnection(object(), client_transport)

    try:
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        await agent_connection.session_update(session_id="session-1", update=v2.schema.IdleSessionStateUpdate())
        await client_connection.ext_notification("vendor/event")
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert not [record for record in caplog.records if record.levelno >= 40]
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_missing_request_handler_returns_method_not_found() -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent_connection = v2.AgentSideConnection(ExtensionAgent(), agent_transport)
    client_connection = v2.ClientSideConnection(object(), client_transport)

    try:
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        with pytest.raises(RequestError, check=lambda error: error.code == -32601):
            await client_connection.new_session(cwd="/workspace")
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_expanded_union_calls_round_trip_with_metadata() -> None:
    configurations: list[tuple[Any, Any, Any]] = []
    elicitations: list[dict[str, Any]] = []

    class ConfigAgent(Agent):
        async def set_config_option(self, config_id, session_id, value, *, type, **kwargs):  # noqa: A002
            assert (config_id, session_id, kwargs) == ("option", "s", {"trace": "config"})
            configurations.append((type, value, kwargs))
            return v2.schema.SetSessionConfigOptionResponse(config_options=[])

    class ElicitationClient:
        async def create_elicitation(self, message, mode, **kwargs):
            assert message == "Input"
            elicitations.append({"mode": mode, **kwargs})
            return v2.schema.DeclineElicitationResponse()

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(ConfigAgent(), agent_transport) as agent_connection,
        v2.ClientSideConnection(ElicitationClient(), client_transport) as client_connection,
    ):
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION,
            info=v2.schema.Implementation(name="test", version="1"),
        )
        for value, tag in [(True, None), ("fast", None), (10, "vendor/number")]:
            await client_connection.set_config_option("option", "s", value, type=tag, trace="config")
        assert [(tag, value) for tag, value, _ in configurations] == [
            ("boolean", True),
            ("id", "fast"),
            ("vendor/number", 10),
        ]
        await agent_connection.create_elicitation(
            "Input",
            "form",
            session_id="s",
            tool_call_id="tool",
            requested_schema=v2.schema.ElicitationSchema(properties={}),
            trace="form",
        )
        await agent_connection.create_elicitation(
            "Input",
            "url",
            request_id=7,
            elicitation_id="e",
            url="https://example.com/",
            trace="url",
        )
        await agent_connection.create_elicitation(
            "Input", "vendor/custom", request_id="rpc-7", elicitation_id="custom-id"
        )
        assert elicitations[0]["session_id"] == "s"
        assert elicitations[0]["tool_call_id"] == "tool"
        assert elicitations[0]["trace"] == "form"
        assert isinstance(elicitations[0]["requested_schema"], v2.schema.ElicitationSchema)
        assert elicitations[1]["request_id"] == 7
        assert elicitations[1]["elicitation_id"] == "e"
        assert elicitations[1]["trace"] == "url"
        assert elicitations[2]["request_id"] == "rpc-7"
        assert elicitations[2]["elicitationId"] == "custom-id"
        with pytest.raises(ValueError):
            await agent_connection.create_elicitation("Input", "vendor/custom")
        with pytest.raises(ValueError):
            await agent_connection.create_elicitation("Input", "vendor/custom", session_id="s", request_id=7)


@pytest.mark.asyncio
async def test_cancelling_a_request_cancels_the_remote_handler() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class SlowAgent(ExtensionAgent):
        async def ext_method(self, method: str, params: Any) -> Any:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    client_transport, agent_transport = memory_transport_pair()
    agent_connection = v2.AgentSideConnection(SlowAgent(), agent_transport)
    client_connection = v2.ClientSideConnection(ExtensionClient(), client_transport)

    try:
        await client_connection.initialize(
            protocol_version=v2.PROTOCOL_VERSION, info=v2.schema.Implementation(name="test-client", version="1.0.0")
        )
        request = asyncio.create_task(client_connection.ext_method("vendor/slow"))
        await asyncio.wait_for(started.wait(), timeout=1)

        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

        await asyncio.wait_for(cancelled.wait(), timeout=1)
    finally:
        await client_connection.close()
        await agent_connection.close()


@pytest.mark.asyncio
async def test_cancel_request_before_the_handler_starts_still_replies() -> None:
    handled: list[str] = []

    class RecordingAgent(ExtensionAgent):
        async def ext_method(self, method: str, params: Any) -> Any:
            handled.append(method)
            return {}

    peer, agent_transport = memory_transport_pair()
    agent_connection = v2.AgentSideConnection(RecordingAgent(), agent_transport)

    try:
        await peer.send({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": initialize_request().model_dump(mode="json", by_alias=True, exclude_none=True),
        })
        assert "result" in await asyncio.wait_for(peer.receive(), timeout=1)

        # Both frames are queued before the connection runs, so the cancel precedes the handler.
        await peer.send({"jsonrpc": "2.0", "id": 1, "method": "_vendor/slow", "params": {}})
        await peer.send({"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 1}})
        response = await asyncio.wait_for(peer.receive(), timeout=1)

        assert (response["id"], response["error"]["code"]) == (1, -32800)
        assert handled == []
    finally:
        await agent_connection.close()


@pytest.mark.asyncio
async def test_beta4_session_auth_and_cancel_methods_round_trip() -> None:
    received: list[tuple[str, dict[str, Any]]] = []
    auth_updates: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    class Beta4Agent(Agent):
        async def auth_status(self, **kwargs: Any) -> v2.schema.AuthStatusResponse:
            received.append(("auth_status", kwargs))
            return v2.schema.AuthStatusResponse(state="authenticated")

        async def archive_session(self, session_id: str, **kwargs: Any) -> None:
            received.append(("archive_session", {"session_id": session_id, **kwargs}))

        async def unarchive_session(self, session_id: str, **kwargs: Any) -> None:
            received.append(("unarchive_session", {"session_id": session_id, **kwargs}))

        async def session_status(self, session_id: str, **kwargs: Any) -> v2.schema.SessionStatusResponse:
            received.append(("session_status", {"session_id": session_id, **kwargs}))
            return v2.schema.SessionStatusResponse(status="open")

        async def session_options(
            self,
            cwd: str,
            additional_directories: list[str] | None = None,
            session_id: str | None = None,
            **kwargs: Any,
        ) -> v2.schema.SessionOptionsResponse:
            received.append((
                "session_options",
                {"cwd": cwd, "additional_directories": additional_directories, "session_id": session_id, **kwargs},
            ))
            return v2.schema.SessionOptionsResponse(config_options=[])

        async def set_session_title(
            self, session_id: str, title: str, **kwargs: Any
        ) -> v2.schema.SetSessionTitleResponse:
            received.append(("set_session_title", {"session_id": session_id, "title": title, **kwargs}))
            return v2.schema.SetSessionTitleResponse(title=title)

        async def cancel_tool_call(self, session_id: str, tool_call_id: str, **kwargs: Any) -> None:
            received.append(("cancel_tool_call", {"session_id": session_id, "tool_call_id": tool_call_id, **kwargs}))

        async def cancel_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> None:
            received.append(("cancel_terminal", {"session_id": session_id, "terminal_id": terminal_id, **kwargs}))

    class Beta4Client(Client):
        async def auth_status_update(
            self, state: str, accounts: list[v2.schema.AuthAccount] | None = None, **kwargs: Any
        ) -> None:
            await auth_updates.put({"state": state, "accounts": accounts, **kwargs})

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(Beta4Agent(), agent_transport) as agent_connection,
        v2.ClientSideConnection(Beta4Client(), client_transport) as client_connection,
    ):
        await client_connection.initialize(v2.PROTOCOL_VERSION, initialize_request().info)

        assert (await client_connection.auth_status(trace="a")).state == "authenticated"
        assert isinstance(await client_connection.archive_session("s-1", trace="b"), v2.schema.ArchiveSessionResponse)
        assert isinstance(
            await client_connection.unarchive_session("s-1", trace="c"), v2.schema.UnarchiveSessionResponse
        )
        assert (await client_connection.session_status("s-1", trace="d")).status == "open"
        options = await client_connection.session_options("/work", additional_directories=["/extra"], session_id="s-1")
        assert options.config_options == []
        assert (await client_connection.set_session_title("s-1", "Renamed")).title == "Renamed"
        assert isinstance(await client_connection.cancel_tool_call("s-1", "call-1"), v2.schema.CancelToolCallResponse)
        assert isinstance(await client_connection.cancel_terminal("s-1", "term-1"), v2.schema.CancelTerminalResponse)

        await agent_connection.auth_status_update(state="unauthenticated", trace="u")
        assert await asyncio.wait_for(auth_updates.get(), timeout=1) == {
            "state": "unauthenticated",
            "accounts": None,
            "trace": "u",
        }

    assert [name for name, _ in received] == [
        "auth_status",
        "archive_session",
        "unarchive_session",
        "session_status",
        "session_options",
        "set_session_title",
        "cancel_tool_call",
        "cancel_terminal",
    ]


@pytest.mark.asyncio
async def test_custom_validator_failure_returns_json_serializable_invalid_params_over_ndjson() -> None:
    server_sock, client_sock = socket.socketpair()
    try:
        agent_reader, agent_writer = await asyncio.open_connection(sock=server_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
        agent_connection = v2.AgentSideConnection(Agent(), agent_writer, agent_reader)
        try:
            init_frame = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 2, "info": {"name": "raw-client", "version": "1.0.0"}},
            }
            client_writer.write((json.dumps(init_frame) + "\n").encode())
            await client_writer.drain()
            init_resp = json.loads(await asyncio.wait_for(client_reader.readline(), timeout=2))
            assert init_resp["id"] == 1
            assert "result" in init_resp

            dup_opt = {"type": "id", "configId": "model", "value": "x"}
            bad_frame = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": "/work", "configOptions": [dup_opt, dup_opt]},
            }
            client_writer.write((json.dumps(bad_frame) + "\n").encode())
            await client_writer.drain()
            bad_resp = json.loads(await asyncio.wait_for(client_reader.readline(), timeout=2))
            assert bad_resp["id"] == 2
            assert bad_resp["error"]["code"] == -32602
            assert bad_resp["error"]["data"]["errors"]
        finally:
            await agent_connection.close()
            client_writer.close()
            await client_writer.wait_closed()
    finally:
        server_sock.close()
        client_sock.close()


@pytest.mark.asyncio
async def test_v2_router_accepts_omitted_and_null_params_for_empty_requests() -> None:
    logout_calls = 0

    class AuthAgent(Agent):
        async def logout(self, **kwargs: Any) -> None:
            nonlocal logout_calls
            logout_calls += 1

    client_transport, agent_transport = memory_transport_pair()
    async with v2.AgentSideConnection(AuthAgent(), agent_transport):
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "raw", "version": "1.0.0"}},
        })
        assert (await asyncio.wait_for(client_transport.receive(), timeout=2))["id"] == 1

        await client_transport.send({"jsonrpc": "2.0", "id": 2, "method": "auth/logout"})
        resp_omitted = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp_omitted == {"jsonrpc": "2.0", "id": 2, "result": {}}

        await client_transport.send({"jsonrpc": "2.0", "id": 3, "method": "auth/logout", "params": None})
        resp_null = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp_null == {"jsonrpc": "2.0", "id": 3, "result": {}}

    assert logout_calls == 2


@pytest.mark.asyncio
async def test_v2_invalid_handler_result_returns_internal_error() -> None:
    class BrokenAgent(Agent):
        async def new_session(self, cwd: str, **kwargs: Any) -> Any:
            return {"unexpected": True}

    client_transport, agent_transport = memory_transport_pair()
    async with (
        v2.AgentSideConnection(BrokenAgent(), agent_transport),
        v2.ClientSideConnection(Client(), client_transport) as client_connection,
    ):
        await client_connection.initialize(v2.PROTOCOL_VERSION, initialize_request().info)
        with pytest.raises(RequestError, check=lambda error: error.code == -32603):
            await client_connection.new_session(cwd="/workspace")


@pytest.mark.asyncio
async def test_meta_cannot_overwrite_validated_protocol_arguments() -> None:
    captured: dict[str, Any] = {}

    class PromptAgent(Agent):
        async def prompt(
            self,
            session_id: str,
            prompt: list[v2.schema.ContentBlock],
            idempotency_key: str | None = None,
            **kwargs: Any,
        ) -> v2.schema.PromptResponse:
            captured.update({
                "session_id": session_id,
                "prompt": prompt,
                "idempotency_key": idempotency_key,
                "extra": kwargs,
            })
            return v2.schema.PromptResponse(message_id="msg-1")

    client_transport, agent_transport = memory_transport_pair()
    async with v2.AgentSideConnection(PromptAgent(), agent_transport):
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "raw", "version": "1.0.0"}},
        })
        await asyncio.wait_for(client_transport.receive(), timeout=2)

        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": "real-session",
                "prompt": [{"type": "text", "text": "hello"}],
                "idempotencyKey": "real-key",
                "_meta": {
                    "session_id": "hijacked",
                    "prompt": [],
                    "idempotency_key": "evil",
                    "trace": "kept",
                },
            },
        })
        resp = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp == {"jsonrpc": "2.0", "id": 2, "result": {"messageId": "msg-1"}}

    assert captured["session_id"] == "real-session"
    assert len(captured["prompt"]) == 1
    assert captured["idempotency_key"] == "real-key"
    assert captured["extra"] == {"trace": "kept"}


@pytest.mark.asyncio
async def test_ndjson_non_empty_batch_returns_invalid_request() -> None:
    server_sock, client_sock = socket.socketpair()
    try:
        agent_reader, agent_writer = await asyncio.open_connection(sock=server_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
        agent = Agent()
        agent_connection = v2.AgentSideConnection(agent, agent_writer, agent_reader)
        try:
            for batch in ([17, True, None], [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}]):
                client_writer.write((json.dumps(batch) + "\n").encode())
                await client_writer.drain()
                resp = json.loads(await asyncio.wait_for(client_reader.readline(), timeout=2))
                assert resp["id"] is None
                assert resp["error"]["code"] == -32600
            assert agent.initialize_calls == 0
        finally:
            await agent_connection.close()
            client_writer.close()
            await client_writer.wait_closed()
    finally:
        server_sock.close()
        client_sock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("via_router", [False, True])
async def test_v2_initialize_negotiation_and_repeat_semantics(via_router: bool) -> None:
    client_transport, agent_transport = memory_transport_pair()
    agent = Agent()
    agent_connection: Any = (
        AgentProtocolRouter(v2=lambda _: agent).connect(agent_transport)
        if via_router
        else v2.AgentSideConnection(agent, agent_transport)
    )
    async with agent_connection:
        # Unsupported older versions return -32022 with {requested, supported} before validating info.
        for req_id, version in ((1, 1), (2, 0)):
            await client_transport.send({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {"protocolVersion": version},
            })
            resp = await asyncio.wait_for(client_transport.receive(), timeout=2)
            assert resp["error"]["code"] == -32022
            assert resp["error"]["data"] == {"requested": version, "supported": [2]}

        # Malformed protocolVersion returns -32602 (never coerced from string).
        for req_id, bad_version in ((3, "2"), (4, None), (5, -1), (6, 65536)):
            await client_transport.send({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {"protocolVersion": bad_version, "info": {"name": "c", "version": "1"}},
            })
            resp = await asyncio.wait_for(client_transport.receive(), timeout=2)
            assert resp["error"]["code"] == -32602

        # Higher version with unparseable capabilities succeeds and selects 2.
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "initialize",
            "params": {"protocolVersion": 65535, "info": {"name": "c", "version": "1"}, "capabilities": 42},
        })
        resp7 = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp7["result"]["protocolVersion"] == 2

        # Sequential repeat initialize before other requests succeeds.
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "c", "version": "1"}},
        })
        resp8 = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp8["result"]["protocolVersion"] == 2

        # A failing repeat leaves the previous successful initialization in effect.
        await client_transport.send({"jsonrpc": "2.0", "id": 9, "method": "initialize", "params": {}})
        resp9 = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp9["error"]["code"] == -32602

        # Subsequent non-initialize request still works (and locks initialization).
        await client_transport.send({"jsonrpc": "2.0", "id": 10, "method": "session/new", "params": {"cwd": "/w"}})
        resp10 = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp10["result"]["sessionId"] == "session:/w"

        # Initialize after a non-initialize request is rejected with -32600.
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "c", "version": "1"}},
        })
        resp11 = await asyncio.wait_for(client_transport.receive(), timeout=2)
        assert resp11["error"]["code"] == -32600


@pytest.mark.asyncio
async def test_v2_live_wire_dispatch_rejects_missing_discriminator_tags() -> None:
    class TagCheckAgent(Agent):
        async def fork_session(self, session_id: str, cwd: str, **kwargs: Any) -> v2.schema.ForkSessionResponse:
            return v2.schema.ForkSessionResponse(session_id="forked")

        async def resume_session(self, session_id: str, cwd: str, **kwargs: Any) -> v2.schema.ResumeSessionResponse:
            return v2.schema.ResumeSessionResponse()

        async def prompt(
            self, session_id: str, prompt: list[v2.schema.ContentBlock], **kwargs: Any
        ) -> v2.schema.PromptResponse:
            return v2.schema.PromptResponse(message_id="m-1")

    client_transport, agent_transport = memory_transport_pair()
    async with v2.AgentSideConnection(TagCheckAgent(), agent_transport):
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "raw", "version": "1"}},
        })
        await asyncio.wait_for(client_transport.receive(), timeout=2)

        for req_id, method, params in (
            (2, "session/new", {"cwd": "/w", "configOptions": [{"configId": "x", "value": "x"}]}),
            (3, "session/fork", {"sessionId": "s", "cwd": "/w", "configOptions": [{"configId": "x", "value": "x"}]}),
            (4, "session/resume", {"sessionId": "s", "cwd": "/w", "configOptions": [{"configId": "x", "value": "x"}]}),
            (5, "session/resume", {"sessionId": "s", "cwd": "/w", "replayFrom": {}}),
            (6, "session/prompt", {"sessionId": "s", "prompt": [{"text": "hi"}]}),
        ):
            await client_transport.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            resp = await asyncio.wait_for(client_transport.receive(), timeout=2)
            assert resp["id"] == req_id
            assert resp["error"]["code"] == -32602


@pytest.mark.asyncio
@pytest.mark.parametrize("via_router", [False, True])
@pytest.mark.parametrize("repeat_version", [1, 2])
async def test_repeat_initialize_serializes_with_requests_and_ignores_notifications_for_locking(
    via_router: bool, repeat_version: int
) -> None:
    repeat_started = asyncio.Event()
    finish_repeat = asyncio.Event()

    class RepeatAgent(ExtensionAgent):
        async def initialize(
            self, protocol_version: int, info: v2.schema.Implementation, **kwargs: Any
        ) -> v2.schema.InitializeResponse:
            response = await super().initialize(protocol_version, info, **kwargs)
            if info.name == "repeat":
                repeat_started.set()
                await finish_repeat.wait()
                response.protocol_version = repeat_version
            return response

    peer, agent_transport = memory_transport_pair()
    agent = RepeatAgent()
    connection = (
        AgentProtocolRouter(v2=lambda _: agent).connect(agent_transport)
        if via_router
        else v2.AgentSideConnection(agent, agent_transport)
    )
    async with connection:
        initialize = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "initial", "version": "1"}},
        }
        await peer.send(initialize)
        assert (await asyncio.wait_for(peer.receive(), timeout=2))["result"]["protocolVersion"] == 2

        await peer.send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": "s"}})
        assert await asyncio.wait_for(agent.notifications.get(), timeout=2) == (
            "cancel",
            v2.schema.CancelSessionNotification(session_id="s"),
        )

        await peer.send({
            **initialize,
            "id": 2,
            "params": {"protocolVersion": 2, "info": {"name": "repeat", "version": "1"}},
        })
        await asyncio.wait_for(repeat_started.wait(), timeout=2)
        await peer.send({"jsonrpc": "2.0", "id": 3, "method": "_vendor/ping", "params": {}})
        await asyncio.sleep(0)
        finish_repeat.set()

        replies = {}
        for _ in range(2):
            reply = await asyncio.wait_for(peer.receive(), timeout=2)
            replies[reply["id"]] = reply
        if repeat_version == 2:
            assert replies[2]["result"]["protocolVersion"] == 2
        else:
            assert replies[2]["error"]["code"] == -32600
        assert replies[3]["result"] == {"method": "vendor/ping", "params": {}}

        await peer.send({**initialize, "id": 4})
        assert (await asyncio.wait_for(peer.receive(), timeout=2))["error"]["code"] == -32600


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_version", ["2", 2.0])
async def test_client_rejects_non_integer_initialize_response(protocol_version: str | float) -> None:
    peer, client_transport = memory_transport_pair()
    async with v2.ClientSideConnection(Client(), client_transport) as client:
        initialize = asyncio.create_task(client.initialize(v2.PROTOCOL_VERSION, initialize_request().info))
        request = await asyncio.wait_for(peer.receive(), timeout=2)
        await peer.send({
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {"protocolVersion": protocol_version, "info": {"name": "raw", "version": "1"}},
        })

        with pytest.raises(ValidationError):
            await asyncio.wait_for(initialize, timeout=2)


@pytest.mark.asyncio
async def test_client_requires_explicit_tags_in_wire_notifications_and_responses() -> None:
    peer, client_transport = memory_transport_pair()
    handler = SessionClient()
    async with v2.ClientSideConnection(handler, client_transport) as client:
        initialize = asyncio.create_task(client.initialize(v2.PROTOCOL_VERSION, initialize_request().info))
        request = await asyncio.wait_for(peer.receive(), timeout=2)
        await peer.send({
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {"protocolVersion": 2, "info": {"name": "raw", "version": "1"}},
        })
        await asyncio.wait_for(initialize, timeout=2)

        for session_id, update in (
            ("missing-tag", {"sessionUpdate": "state_update"}),
            ("tagged", {"sessionUpdate": "state_update", "state": "idle"}),
        ):
            await peer.send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": session_id, "update": update},
            })
        assert await asyncio.wait_for(handler.updates.get(), timeout=2) == v2.schema.UpdateSessionNotification(
            session_id="tagged", update=v2.schema.IdleSessionStateUpdate()
        )

        status = asyncio.create_task(client.session_status("tagged"))
        request = await asyncio.wait_for(peer.receive(), timeout=2)
        await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": {"status": "open", "state": {}}})
        assert (await asyncio.wait_for(status, timeout=2)).state is None


@pytest.mark.asyncio
async def test_beta8_quota_rewind_and_token_usage_round_trip() -> None:
    received: list[tuple[str, dict[str, Any]]] = []
    quota_updates: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    sample_pool = v2.schema.QuotaPool(
        pool_id="plan",
        label="Plan usage",
        url="https://example.com/usage",  # type: ignore[arg-type]
        state="available",
        meters=[
            v2.schema.QuotaMeter(
                meter_id="5h",
                used_percent=25.0,
                resets_at="2026-12-22T00:00:00Z",  # type: ignore[arg-type]
                status="ok",
            )
        ],
    )

    class Beta8Agent(Agent):
        def on_connect(self, connection: v2.AgentSideConnection) -> None:
            self.connection = connection

        async def quota_status(self, **kwargs: Any) -> v2.schema.QuotaStatusResponse:
            received.append(("quota_status", kwargs))
            return v2.schema.QuotaStatusResponse(pools=[sample_pool])

        async def rewind_session(self, session_id: str, cursor_id: str, **kwargs: Any) -> None:
            received.append(("rewind_session", {"session_id": session_id, "cursor_id": cursor_id, **kwargs}))
            await self.connection.session_update(
                session_id=session_id,
                update=v2.schema.SessionRewoundUpdate(cursor_id=cursor_id),
            )

    class Beta8Client(SessionClient):
        async def quota_status_update(self, pools: list[v2.schema.QuotaPool], **kwargs: Any) -> None:
            await quota_updates.put({"pools": pools, **kwargs})

    client_transport, agent_transport = memory_transport_pair()
    client = Beta8Client()
    async with (
        v2.AgentSideConnection(Beta8Agent(), agent_transport) as agent_connection,
        v2.ClientSideConnection(client, client_transport) as client_connection,
    ):
        await client_connection.initialize(v2.PROTOCOL_VERSION, initialize_request().info)

        quota = await client_connection.quota_status(trace="q")
        assert quota.pools == [sample_pool]

        rewind = await client_connection.rewind_session("s-1", "cursor-1", trace="r")
        assert isinstance(rewind, v2.schema.RewindSessionResponse)
        rewound_update = await asyncio.wait_for(client.updates.get(), timeout=1)
        assert isinstance(rewound_update.update, v2.schema.SessionRewoundUpdate)
        assert rewound_update.update.cursor_id == "cursor-1"

        await agent_connection.quota_status_update(pools=[sample_pool], trace="qu")
        assert await asyncio.wait_for(quota_updates.get(), timeout=1) == {"pools": [sample_pool], "trace": "qu"}

        await agent_connection.session_update(
            session_id="s-1",
            update=v2.schema.TokenUsageUpdate(usage=v2.schema.Usage(total_tokens=42), model="claude-sonnet-4-5"),
        )
        token_update = await asyncio.wait_for(client.updates.get(), timeout=1)
        assert isinstance(token_update.update, v2.schema.TokenUsageUpdate)
        assert token_update.update.usage.total_tokens == 42
        assert token_update.update.model == "claude-sonnet-4-5"

        await agent_connection.session_update(
            session_id="s-1",
            update=v2.schema.UsageUpdate(used=None, cumulative_usage=v2.schema.CumulativeUsage(total_tokens=42)),
        )
        usage_update = await asyncio.wait_for(client.updates.get(), timeout=1)
        assert isinstance(usage_update.update, v2.schema.UsageUpdate)
        assert usage_update.update.model_dump(mode="json", by_alias=True, exclude_unset=True) == {
            "sessionUpdate": "usage_update",
            "used": None,
            "cumulativeUsage": {"totalTokens": 42},
        }

    assert received == [
        ("quota_status", {"trace": "q"}),
        ("rewind_session", {"session_id": "s-1", "cursor_id": "cursor-1", "trace": "r"}),
    ]


@pytest.mark.asyncio
async def test_quota_status_accepts_omitted_and_null_params() -> None:
    calls = 0

    class QuotaAgent(Agent):
        async def quota_status(self, **kwargs: Any) -> v2.schema.QuotaStatusResponse:
            nonlocal calls
            calls += 1
            return v2.schema.QuotaStatusResponse(pools=[])

    client_transport, agent_transport = memory_transport_pair()
    async with v2.AgentSideConnection(QuotaAgent(), agent_transport):
        await client_transport.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "raw", "version": "1.0.0"}},
        })
        await asyncio.wait_for(client_transport.receive(), timeout=2)

        await client_transport.send({"jsonrpc": "2.0", "id": 2, "method": "quota/status"})
        assert await asyncio.wait_for(client_transport.receive(), timeout=2) == {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"pools": []},
        }

        await client_transport.send({"jsonrpc": "2.0", "id": 3, "method": "quota/status", "params": None})
        assert await asyncio.wait_for(client_transport.receive(), timeout=2) == {
            "jsonrpc": "2.0",
            "id": 3,
            "result": {"pools": []},
        }

    assert calls == 2

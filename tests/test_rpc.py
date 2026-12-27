import asyncio
import json
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import AnyUrl

from acp import (
    AcceptElicitationResponse,
    Agent,
    AuthenticateResponse,
    Client,
    CreateTerminalResponse,
    DeclineElicitationResponse,
    ElicitationFormRequestMode,
    ElicitationFormSessionMode,
    ElicitationMode,
    ElicitationSchema,
    ElicitationStringPropertySchema,
    ElicitationUrlRequestMode,
    ElicitationUrlSessionMode,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptRequest,
    PromptResponse,
    RequestPermissionRequest,
    RequestPermissionResponse,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    WriteTextFileResponse,
    connect_to_agent,
    spawn_agent_process,
)
from acp._transport import memory_transport_pair
from acp.connection import Connection, StreamEvent
from acp.core import AgentSideConnection, ClientSideConnection
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    AudioContentBlock,
    ClientCapabilities,
    ClientSessionCapabilities,
    DeniedOutcome,
    EmbeddedResourceContentBlock,
    EnvVariable,
    ForkSessionResponse,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    ListSessionsResponse,
    McpServerStdio,
    NoticeCapabilities,
    PermissionOption,
    ResourceContentBlock,
    ResumeSessionResponse,
    SessionUpdateNotice,
    SessionUpdateSubagentUpdate,
    SseMcpServer,
    SubagentCapabilities,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)
from tests.conftest import TestAgent, TestClient

# ------------------------ Tests --------------------------


@pytest.mark.asyncio
async def test_initialize_and_new_session(connect):
    _, agent_conn = connect()

    resp = await agent_conn.initialize(protocol_version=1)
    assert isinstance(resp, InitializeResponse)
    assert resp.protocol_version == 1

    new_sess = await agent_conn.new_session(mcp_servers=[], cwd="/test")
    assert new_sess.session_id == "test-session-123"

    load_resp = await agent_conn.load_session(session_id=new_sess.session_id, cwd="/test", mcp_servers=[])
    assert isinstance(load_resp, LoadSessionResponse)

    auth_resp = await agent_conn.authenticate(method_id="password")
    assert isinstance(auth_resp, AuthenticateResponse)

    mode_resp = await agent_conn.set_session_mode(session_id=new_sess.session_id, mode_id="ask")
    assert isinstance(mode_resp, SetSessionModeResponse)


@pytest.mark.asyncio
async def test_bidirectional_file_ops(client, connect):
    client.files["/test/file.txt"] = "Hello, World!"
    client_conn, _ = connect()

    # Agent asks client to read
    res = await client_conn.read_text_file(session_id="sess", path="/test/file.txt")
    assert res.content == "Hello, World!"

    # Agent asks client to write
    write_result = await client_conn.write_text_file(session_id="sess", path="/test/file.txt", content="Updated")
    assert isinstance(write_result, WriteTextFileResponse)
    assert client.files["/test/file.txt"] == "Updated"


@pytest.mark.asyncio
async def test_cancel_notification_and_capture_wire(connect, agent):
    _, agent_conn = connect()
    # Send cancel notification from client-side connection to agent
    await agent_conn.cancel(session_id="test-123")

    # Read raw line from server peer (it will be consumed by agent receive loop quickly).
    # Instead, wait a brief moment and assert agent recorded it.
    for _ in range(50):
        if agent.cancellations:
            break
        await asyncio.sleep(0.01)
    assert agent.cancellations == ["test-123"]


@pytest.mark.asyncio
async def test_session_notifications_flow(connect, client):
    client_conn, _ = connect()

    # Agent -> Client notifications
    await client_conn.session_update(
        session_id="sess",
        update=AgentMessageChunk(
            session_update="agent_message_chunk",
            content=TextContentBlock(type="text", text="Hello"),
        ),
    )
    await client_conn.session_update(
        session_id="sess",
        update=UserMessageChunk(
            session_update="user_message_chunk",
            content=TextContentBlock(type="text", text="World"),
        ),
    )

    # Wait for async dispatch
    for _ in range(50):
        if len(client.notifications) >= 2:
            break
        await asyncio.sleep(0.01)
    assert len(client.notifications) >= 2
    assert client.notifications[0].session_id == "sess"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_metadata", [False, True])
async def test_session_update_serializes_nested_metadata_and_discriminators(server, agent, with_metadata: bool):
    outer_meta = {"outer": "value"} if with_metadata else {}
    inner_meta = {"inner": "value"} if with_metadata else {}
    update = AgentMessageChunk(
        content=TextContentBlock(text="demo", field_meta=inner_meta or None),
        field_meta=outer_meta or None,
    )
    async with AgentSideConnection(agent, server.server_writer, server.server_reader) as conn:
        await conn.session_update(session_id="s", update=update)
        frame = json.loads(await asyncio.wait_for(server.client_reader.readline(), timeout=1))

    expected: dict[str, Any] = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "demo"}}
    if with_metadata:
        expected["_meta"] = outer_meta
        expected["content"]["_meta"] = inner_meta
    assert frame == {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s", "update": expected}}


@pytest.mark.asyncio
async def test_subagent_title_patch_reaches_client(agent, client) -> None:
    client_transport, agent_transport = memory_transport_pair()
    wire: list[StreamEvent] = []
    async with (
        AgentSideConnection(agent, agent_transport) as server,
        ClientSideConnection(client, client_transport, observers=[wire.append]) as connection,
    ):
        await connection.initialize(
            protocol_version=1, client_capabilities=ClientCapabilities(subagents=SubagentCapabilities())
        )
        patches: list[dict[str, Any]] = [{"title": "old"}, {}, {"title": None}]
        for fields in patches:
            await server.session_update("parent", SessionUpdateSubagentUpdate(session_id="child", **fields))
        await connection.prompt(session_id="parent", prompt=[])

    params = [event.message["params"] for event in wire if event.message.get("method") == "session/update"]
    child = {"sessionUpdate": "subagent_update", "sessionId": "child"}
    assert params == [{"sessionId": "parent", "update": {**child, **fields}} for fields in patches]

    title = None
    titles = []
    for notification, fields in zip(client.notifications, patches, strict=True):
        assert notification.session_id == "parent"
        update = notification.update
        assert isinstance(update, SessionUpdateSubagentUpdate)
        assert update.session_id == "child"
        assert ("title" in update.model_fields_set) == ("title" in fields)
        if "title" in update.model_fields_set:
            title = update.title
        titles.append(title)
    assert titles == ["old", "old", None]


@pytest.mark.asyncio
async def test_session_notice_reaches_client(connect, client):
    agent_side, client_side = connect()
    await client_side.initialize(
        protocol_version=1,
        client_capabilities=ClientCapabilities(session=ClientSessionCapabilities(notices=NoticeCapabilities())),
    )
    session = await client_side.new_session(cwd="/workspace")
    await agent_side.session_update(
        session_id=session.session_id,
        update=SessionUpdateNotice(
            severity="warning",
            title="Context is nearly full",
            description="Start a new session soon.",
            field_meta={"source": "context-monitor"},
        ),
    )
    # A completed prompt also waits for earlier updates for this session.
    await client_side.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="Continue")])

    notification = client.notifications[0]
    assert notification.session_id == session.session_id
    assert isinstance(notification.update, SessionUpdateNotice)
    assert notification.update.model_dump(by_alias=True, exclude_none=True) == {
        "sessionUpdate": "notice",
        "severity": "warning",
        "title": "Context is nearly full",
        "description": "Start a new session soon.",
        "_meta": {"source": "context-monitor"},
    }


@pytest.mark.asyncio
async def test_response_waits_for_preceding_notification(server):
    notification_started = asyncio.Event()
    release_notification = asyncio.Event()

    class _BlockingClient(TestClient):
        async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
            notification_started.set()
            await release_notification.wait()
            await super().session_update(session_id, update, **kwargs)

    client = _BlockingClient()
    conn = ClientSideConnection(client, server.client_writer, server.client_reader)
    request = asyncio.create_task(
        conn.prompt(session_id="sess", prompt=[TextContentBlock(type="text", text="question")])
    )

    request_message = json.loads(await server.server_reader.readline())
    notification = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "sess",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "answer"},
            },
        },
    }
    response = {"jsonrpc": "2.0", "id": request_message["id"], "result": {"stopReason": "end_turn"}}
    server.server_writer.write((json.dumps(notification) + "\n" + json.dumps(response) + "\n").encode())
    await server.server_writer.drain()

    await asyncio.wait_for(notification_started.wait(), timeout=1)
    await asyncio.sleep(0)
    assert not request.done()

    release_notification.set()
    prompt_response = await asyncio.wait_for(request, timeout=1)
    assert prompt_response.stop_reason == "end_turn"
    assert len(client.notifications) == 1
    assert client.notifications[0].session_id == "sess"
    await conn.close()


@pytest.mark.asyncio
async def test_error_response_waits_for_preceding_notification(server):
    notification_started = asyncio.Event()
    release_notification = asyncio.Event()

    class _BlockingClient(TestClient):
        async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
            notification_started.set()
            await release_notification.wait()

    conn = ClientSideConnection(_BlockingClient(), server.client_writer, server.client_reader)
    request = asyncio.create_task(
        conn.prompt(session_id="sess", prompt=[TextContentBlock(type="text", text="question")])
    )

    request_message = json.loads(await server.server_reader.readline())
    notification = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "sess",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "partial answer"},
            },
        },
    }
    response = {
        "jsonrpc": "2.0",
        "id": request_message["id"],
        "error": {"code": -32603, "message": "prompt failed"},
    }
    server.server_writer.write((json.dumps(notification) + "\n" + json.dumps(response) + "\n").encode())
    await server.server_writer.drain()

    await asyncio.wait_for(notification_started.wait(), timeout=1)
    await asyncio.sleep(0)
    assert not request.done()

    release_notification.set()
    with pytest.raises(RequestError, match="prompt failed"):
        await asyncio.wait_for(request, timeout=1)
    await conn.close()


@pytest.mark.asyncio
async def test_notification_can_await_nested_request(server):
    notification_finished = asyncio.Event()

    class _NestedPromptClient(TestClient):
        def __init__(self) -> None:
            super().__init__()
            self.conn: Agent | None = None
            self.nested_result: PromptResponse | None = None

        def on_connect(self, conn: Agent) -> None:
            self.conn = conn

        async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
            assert self.conn is not None
            self.nested_result = await self.conn.prompt(
                session_id=session_id,
                prompt=[TextContentBlock(type="text", text="nested question")],
            )
            notification_finished.set()

    client = _NestedPromptClient()
    conn = ClientSideConnection(client, server.client_writer, server.client_reader)
    outer_request = asyncio.create_task(
        conn.prompt(session_id="sess", prompt=[TextContentBlock(type="text", text="outer question")])
    )
    outer_message = json.loads(await server.server_reader.readline())

    notification = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "sess",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "answer"},
            },
        },
    }
    server.server_writer.write((json.dumps(notification) + "\n").encode())
    await server.server_writer.drain()

    nested_message = json.loads(await asyncio.wait_for(server.server_reader.readline(), timeout=1))
    nested_response = {"jsonrpc": "2.0", "id": nested_message["id"], "result": {"stopReason": "end_turn"}}
    server.server_writer.write((json.dumps(nested_response) + "\n").encode())
    await server.server_writer.drain()

    await asyncio.wait_for(notification_finished.wait(), timeout=1)
    assert client.nested_result is not None
    assert client.nested_result.stop_reason == "end_turn"

    outer_response = {"jsonrpc": "2.0", "id": outer_message["id"], "result": {"stopReason": "end_turn"}}
    server.server_writer.write((json.dumps(outer_response) + "\n").encode())
    await server.server_writer.drain()
    assert (await asyncio.wait_for(outer_request, timeout=1)).stop_reason == "end_turn"
    await conn.close()


@pytest.mark.asyncio
async def test_on_connect_create_terminal_handle(server):
    class _TerminalAgent(Agent):
        __test__ = False

        def __init__(self) -> None:
            self._conn: Client | None = None
            self.handle_id: str | None = None

        def on_connect(self, conn: Client) -> None:
            self._conn = conn

        async def prompt(
            self,
            session_id: str,
            prompt: list[TextContentBlock],
            **kwargs: Any,
        ) -> PromptResponse:
            assert self._conn is not None
            handle = await self._conn.create_terminal(command="echo", session_id=session_id)
            self.handle_id = handle.terminal_id
            return PromptResponse(stop_reason="end_turn")

    class _TerminalClient(TestClient):
        __test__ = False

        async def create_terminal(
            self,
            session_id: str,
            command: str,
            args: list[str] | None = None,
            env: list[EnvVariable] | None = None,
            cwd: str | None = None,
            output_byte_limit: int | None = None,
            **kwargs: Any,
        ) -> CreateTerminalResponse:
            return CreateTerminalResponse(terminal_id="term-123")

    agent = _TerminalAgent()
    client = _TerminalClient()
    agent_conn = AgentSideConnection(agent, server.server_writer, server.server_reader, listening=True)
    client_conn = ClientSideConnection(client, server.client_writer, server.client_reader)

    await client_conn.prompt(session_id="sess", prompt=[TextContentBlock(type="text", text="start")])
    assert agent.handle_id == "term-123"

    await client_conn.close()
    await agent_conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "scope", "expected_mode"),
    [
        ("form", "session", ElicitationFormSessionMode),
        ("form", "request", ElicitationFormRequestMode),
        ("url", "session", ElicitationUrlSessionMode),
        ("url", "request", ElicitationUrlRequestMode),
    ],
)
async def test_elicitation_meta_cannot_override_validated_arguments(kind, scope, expected_mode) -> None:
    calls = []

    class DecliningClient(Client):
        async def create_elicitation(
            self, message: str, mode: ElicitationMode, **kwargs: Any
        ) -> DeclineElicitationResponse:
            calls.append((message, mode, kwargs))
            return DeclineElicitationResponse()

    fixture = Path(__file__).parent / "golden" / "create_elicitation_request_titled_multiselect.json"
    params = json.loads(fixture.read_text(encoding="utf-8"))
    if scope == "request":
        del params["sessionId"]
        params["requestId"] = 42
    if kind == "url":
        del params["requestedSchema"]
        params.update(mode="url", elicitationId="elicitation-1", url="https://example.com/login")
    params["_meta"] = {"message": "metadata", "mode": "compact", "trace": "abc"}

    transport, peer = memory_transport_pair()
    async with connect_to_agent(DecliningClient(), transport, use_unstable_protocol=True):
        await peer.send({"jsonrpc": "2.0", "id": 1, "method": "elicitation/create", "params": params})
        response = await asyncio.wait_for(peer.receive(), timeout=1)

    [(message, mode, kwargs)] = calls
    assert message == "Pick areas"
    assert isinstance(mode, expected_mode)
    if scope == "session":
        assert mode.session_id == "session-1"
    else:
        assert mode.request_id == 42
    if kind == "form":
        assert mode.requested_schema.model_dump(by_alias=True, exclude_none=True) == params["requestedSchema"]
    else:
        assert mode.elicitation_id == "elicitation-1"
        assert str(mode.url) == "https://example.com/login"
    assert kwargs["trace"] == "abc"
    assert response == {"jsonrpc": "2.0", "id": 1, "result": {"action": "decline"}}


@pytest.mark.asyncio
async def test_create_form_elicitation_roundtrip(connect, client):
    agent_conn, _ = connect(use_unstable_protocol=True)
    requested_schema = ElicitationSchema(
        properties={"target": ElicitationStringPropertySchema(type="string")},
        required=["target"],
    )

    response = await agent_conn.create_elicitation(
        message="Need deployment target",
        mode=ElicitationFormSessionMode(
            session_id="sess",
            tool_call_id="tool-1",
            requested_schema=requested_schema,
        ),
        trace_id="trace-1",
    )

    assert isinstance(response, AcceptElicitationResponse)
    assert len(client.elicitation_requests) == 1
    message, mode, metadata = client.elicitation_requests[0]
    assert message == "Need deployment target"
    assert isinstance(mode, ElicitationFormSessionMode)
    assert mode.session_id == "sess"
    assert mode.tool_call_id == "tool-1"
    assert mode.requested_schema.required == ["target"]
    assert metadata == {"trace_id": "trace-1"}


@pytest.mark.asyncio
async def test_create_form_elicitation_preserves_explicit_schema_defaults() -> None:
    transport, peer = memory_transport_pair()

    async def handle_peer() -> dict[str, Any]:
        request = await asyncio.wait_for(peer.receive(), timeout=1)
        assert request is not None
        await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": {"action": "decline"}})
        return request

    class MinimalAgent(Agent):
        pass

    peer_task = asyncio.create_task(handle_peer())
    async with AgentSideConnection(MinimalAgent(), transport, use_unstable_protocol=True) as agent_conn:
        response = await agent_conn.create_elicitation(
            message="Confirm action",
            mode=ElicitationFormSessionMode(
                session_id="sess",
                requested_schema=ElicitationSchema(type="object", properties={}),
            ),
        )
    sent = await peer_task

    assert isinstance(response, DeclineElicitationResponse)
    assert sent["params"]["requestedSchema"] == {"type": "object", "properties": {}}


@pytest.mark.asyncio
async def test_create_url_elicitation_and_complete_roundtrip(connect, client):
    agent_conn, _ = connect(use_unstable_protocol=True)

    response = await agent_conn.create_elicitation(
        message="Open authorization page",
        mode=ElicitationUrlRequestMode(
            request_id="req-1",
            elicitation_id="elicitation-1",
            url=AnyUrl("https://example.com/auth"),
        ),
    )
    await agent_conn.complete_elicitation(elicitation_id="elicitation-1", source="browser")

    assert isinstance(response, AcceptElicitationResponse)
    assert len(client.elicitation_requests) == 1
    message, mode, metadata = client.elicitation_requests[0]
    assert message == "Open authorization page"
    assert isinstance(mode, ElicitationUrlRequestMode)
    assert mode.request_id == "req-1"
    assert mode.elicitation_id == "elicitation-1"
    assert str(mode.url) == "https://example.com/auth"
    assert metadata == {}

    for _ in range(50):
        if client.completed_elicitations:
            break
        await asyncio.sleep(0.01)
    assert len(client.completed_elicitations) == 1
    assert client.completed_elicitations[0].elicitation_id == "elicitation-1"
    assert client.completed_elicitations[0].field_meta == {"source": "browser"}


@pytest.mark.asyncio
async def test_concurrent_reads(connect, client):
    for i in range(5):
        client.files[f"/test/file{i}.txt"] = f"Content {i}"
    client_conn, _ = connect()

    async def read_one(i: int):
        return await client_conn.read_text_file(session_id="sess", path=f"/test/file{i}.txt")

    results = await asyncio.gather(*(read_one(i) for i in range(5)))
    for i, res in enumerate(results):
        assert res.content == f"Content {i}"


@pytest.mark.asyncio
async def test_pending_request_fails_when_remote_sends_eof(server):
    conn = Connection(lambda method, params, is_notification: None, server.client_writer, server.client_reader)
    request = asyncio.create_task(conn.send_request("ping", {"value": 1}))

    await asyncio.sleep(0.05)
    server.server_writer.close()
    await server.server_writer.wait_closed()

    with pytest.raises(ConnectionError, match="Connection closed"):
        await asyncio.wait_for(request, timeout=1.0)

    await conn.close()


@pytest.mark.asyncio
async def test_new_requests_fail_fast_after_remote_eof(server):
    conn = Connection(lambda method, params, is_notification: None, server.client_writer, server.client_reader)

    server.server_writer.close()
    await server.server_writer.wait_closed()
    await asyncio.sleep(0.05)

    with pytest.raises(ConnectionError, match="Connection closed"):
        await asyncio.wait_for(conn.send_request("ping", {"value": 1}), timeout=1.0)

    await conn.close()


@pytest.mark.asyncio
async def test_invalid_params_results_in_error_response(connect, server):
    # Only start agent-side (server) so we can inject raw request from client socket
    connect(connect_agent=True, connect_client=False)

    # Send initialize without the required protocolVersion field.
    req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    server.client_writer.write((json.dumps(req) + "\n").encode())
    await server.client_writer.drain()

    # Read response
    line = await asyncio.wait_for(server.client_reader.readline(), timeout=1)
    resp = json.loads(line)
    assert resp["id"] == 1
    assert "error" in resp
    assert resp["error"]["code"] == -32602  # invalid params


@pytest.mark.asyncio
async def test_initialize_accepts_legacy_string_protocol_version(connect, server):
    # Only start agent-side (server) so we can inject raw request from client socket.
    connect(connect_agent=True, connect_client=False)

    req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    server.client_writer.write((json.dumps(req) + "\n").encode())
    await server.client_writer.drain()

    line = await asyncio.wait_for(server.client_reader.readline(), timeout=1)
    resp = json.loads(line)
    assert resp["id"] == 1
    assert "error" not in resp
    assert resp["result"]["protocolVersion"] == 1


@pytest.mark.asyncio
async def test_method_not_found_results_in_error_response(connect, server):
    connect(connect_agent=True, connect_client=False)

    req = {"jsonrpc": "2.0", "id": 2, "method": "unknown/method", "params": {}}
    server.client_writer.write((json.dumps(req) + "\n").encode())
    await server.client_writer.drain()

    line = await asyncio.wait_for(server.client_reader.readline(), timeout=1)
    resp = json.loads(line)
    assert resp["id"] == 2
    assert resp["error"]["code"] == -32601  # method not found


@pytest.mark.asyncio
async def test_set_session_mode_and_extensions(connect, agent, client):
    client_conn, agent_conn = connect()

    # setSessionMode
    resp = await agent_conn.set_session_mode(session_id="sess", mode_id="yolo")
    assert isinstance(resp, SetSessionModeResponse)

    # extMethod
    echo = await agent_conn.ext_method("example.com/echo", {"x": 1})
    assert echo == {"echo": {"x": 1}}

    # extNotification
    await agent_conn.ext_notification("note", {"y": 2})
    # allow dispatch
    await asyncio.sleep(0.05)
    assert agent.ext_notes and agent.ext_notes[-1][0] == "note"

    # client extension method
    ping = await client_conn.ext_method("example.com/ping", {"k": 3})
    assert ping == {"response": "pong", "params": {"k": 3}}
    assert client.ext_calls and client.ext_calls[-1] == ("example.com/ping", {"k": 3})


@pytest.mark.asyncio
async def test_set_config_option(connect, agent, client):
    _, agent_conn = connect()

    resp = await agent_conn.set_config_option(session_id="sess", config_id="theme", value="dark")
    assert isinstance(resp, SetSessionConfigOptionResponse)
    assert resp.config_options == []
    assert agent.config_option_calls == [("theme", "sess", "dark")]


@pytest.mark.asyncio
async def test_set_config_option_boolean(connect, agent, client):
    _, agent_conn = connect()

    resp = await agent_conn.set_config_option(session_id="sess", config_id="brave_mode", value=True)
    assert isinstance(resp, SetSessionConfigOptionResponse)
    assert resp.config_options == []
    assert agent.config_option_calls == [("brave_mode", "sess", True)]


@pytest.mark.asyncio
async def test_list_sessions_stable(connect, agent, client):
    _, agent_conn = connect()

    resp = await agent_conn.list_sessions()
    assert isinstance(resp, ListSessionsResponse)
    assert resp.sessions == []


@pytest.mark.asyncio
async def test_session_additional_directories_roundtrip(server):
    class _AdditionalDirectoriesAgent(TestAgent):
        __test__ = False

        def __init__(self) -> None:
            super().__init__()
            self.calls: dict[str, list[str] | None] = {}

        async def new_session(
            self,
            cwd: str,
            additional_directories: list[str] | None = None,
            mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
            **kwargs: Any,
        ) -> NewSessionResponse:
            self.calls["new"] = additional_directories
            return NewSessionResponse(session_id="sess")

        async def load_session(
            self,
            cwd: str,
            session_id: str,
            additional_directories: list[str] | None = None,
            mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
            **kwargs: Any,
        ) -> LoadSessionResponse | None:
            self.calls["load"] = additional_directories
            return LoadSessionResponse()

        async def list_sessions(
            self,
            cursor: str | None = None,
            cwd: str | None = None,
            **kwargs: Any,
        ) -> ListSessionsResponse:
            self.calls["list"] = None
            return ListSessionsResponse(sessions=[])

        async def fork_session(
            self,
            cwd: str,
            session_id: str,
            additional_directories: list[str] | None = None,
            mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
            **kwargs: Any,
        ) -> ForkSessionResponse:
            self.calls["fork"] = additional_directories
            return ForkSessionResponse(session_id="forked")

        async def resume_session(
            self,
            cwd: str,
            session_id: str,
            additional_directories: list[str] | None = None,
            mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
            **kwargs: Any,
        ) -> ResumeSessionResponse:
            self.calls["resume"] = additional_directories
            return ResumeSessionResponse()

    agent = _AdditionalDirectoriesAgent()
    agent_side = AgentSideConnection(
        cast(Agent, agent),
        server.server_writer,
        server.server_reader,
        listening=True,
        use_unstable_protocol=True,
    )
    client_side = ClientSideConnection(
        TestClient(),
        server.client_writer,
        server.client_reader,
        use_unstable_protocol=True,
    )
    directories = ["/workspace/lib", "/workspace/tools"]

    await client_side.new_session(cwd="/workspace", additional_directories=directories)
    await client_side.load_session(cwd="/workspace", session_id="sess", additional_directories=directories)
    await client_side.list_sessions(cwd="/workspace")
    await client_side.fork_session(cwd="/workspace", session_id="sess", additional_directories=directories)
    await client_side.resume_session(cwd="/workspace", session_id="sess", additional_directories=directories)

    assert agent.calls == {
        "new": directories,
        "load": directories,
        "list": None,
        "fork": directories,
        "resume": directories,
    }

    await client_side.close()
    await agent_side.close()


@pytest.mark.asyncio
async def test_ignore_invalid_messages(connect, server):
    connect(connect_agent=True, connect_client=False)

    # Message without id and method
    msg1 = {"jsonrpc": "2.0"}
    server.client_writer.write((json.dumps(msg1) + "\n").encode())
    await server.client_writer.drain()

    # Message without jsonrpc and without id/method
    msg2 = {"foo": "bar"}
    server.client_writer.write((json.dumps(msg2) + "\n").encode())
    await server.client_writer.drain()

    # Should not receive any response lines
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(server.client_reader.readline(), timeout=0.1)


@pytest.mark.asyncio
async def test_blank_lines_skipped(connect, server):
    connect(connect_agent=True, connect_client=False)

    for noise in [b"\n", b"  \n", b"\r\n"]:
        server.client_writer.write(noise)
    req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    server.client_writer.write((json.dumps(req) + "\n").encode())
    await server.client_writer.drain()

    resp = json.loads(await asyncio.wait_for(server.client_reader.readline(), timeout=1))
    assert resp["id"] == 1 and "result" in resp


class _ExampleAgent(Agent):
    __test__ = False

    def __init__(self) -> None:
        self._conn: Client | None = None
        self.permission_response: RequestPermissionResponse | None = None
        self.prompt_requests: list[PromptRequest] = []

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: ClientCapabilities | None = None,
        client_info: Implementation | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        return InitializeResponse(protocol_version=protocol_version)

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        return NewSessionResponse(session_id="sess_demo")

    async def prompt(
        self,
        session_id: str,
        prompt: list[
            TextContentBlock
            | ImageContentBlock
            | AudioContentBlock
            | ResourceContentBlock
            | EmbeddedResourceContentBlock
        ],
        **kwargs: Any,
    ) -> PromptResponse:
        assert self._conn is not None
        self.prompt_requests.append(PromptRequest(prompt=prompt, session_id=session_id, field_meta=kwargs or None))

        await self._conn.session_update(
            session_id,
            AgentMessageChunk(content=TextContentBlock(text="I'll help you with that.")),
        )

        await self._conn.session_update(
            session_id,
            ToolCallStart(
                tool_call_id="call_1",
                title="Modifying configuration",
                kind="edit",
                status="pending",
                locations=[ToolCallLocation(path="/project/config.json")],
                raw_input={"path": "/project/config.json"},
            ),
        )

        permission_request = {
            "session_id": session_id,
            "tool_call": ToolCallUpdate(
                tool_call_id="call_1",
                title="Modifying configuration",
                kind="edit",
                status="pending",
                locations=[ToolCallLocation(path="/project/config.json")],
                raw_input={"path": "/project/config.json"},
            ),
            "options": [
                PermissionOption(kind="allow_once", name="Allow", option_id="allow"),
                PermissionOption(kind="reject_once", name="Reject", option_id="reject"),
            ],
        }
        response = await self._conn.request_permission(**permission_request)
        self.permission_response = response

        if isinstance(response.outcome, AllowedOutcome) and response.outcome.option_id == "allow":
            await self._conn.session_update(
                session_id,
                ToolCallProgress(
                    tool_call_id="call_1",
                    status="completed",
                    raw_output={"success": True},
                ),
            )
            await self._conn.session_update(
                session_id,
                AgentMessageChunk(content=TextContentBlock(text="Done.")),
            )

        return PromptResponse(stop_reason="end_turn")


class _ExampleClient(TestClient):
    __test__ = False

    def __init__(self) -> None:
        super().__init__()
        self.permission_requests: list[RequestPermissionRequest] = []

    async def request_permission(
        self,
        session_id: str | RequestPermissionRequest,
        tool_call: ToolCallUpdate | None = None,
        options: list[PermissionOption] | None = None,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        if isinstance(session_id, RequestPermissionRequest):
            params = session_id
        else:
            assert tool_call is not None and options is not None
            params = RequestPermissionRequest(
                options=options,
                session_id=session_id,
                tool_call=tool_call,
                field_meta=kwargs or None,
            )
        self.permission_requests.append(params)
        if not params.options:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        option = params.options[0]
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=option.option_id, outcome="selected"))


@pytest.mark.asyncio
@pytest.mark.parametrize("agent,client", [(_ExampleAgent(), _ExampleClient())])
async def test_example_agent_permission_flow(connect, client, agent):
    _, agent_conn = connect()

    init = await agent_conn.initialize(protocol_version=1)
    assert init.protocol_version == 1

    session = await agent_conn.new_session(mcp_servers=[], cwd="/workspace")
    assert session.session_id == "sess_demo"

    resp = await agent_conn.prompt(
        session_id=session.session_id,
        prompt=[TextContentBlock(type="text", text="Please edit config")],
    )
    assert resp.stop_reason == "end_turn"
    for _ in range(50):
        if len(client.notifications) >= 4:
            break
        await asyncio.sleep(0.02)

    assert len(client.notifications) >= 4
    session_updates = [getattr(note.update, "session_update", None) for note in client.notifications]
    assert session_updates[:4] == ["agent_message_chunk", "tool_call", "tool_call_update", "agent_message_chunk"]

    first_message = client.notifications[0].update
    assert isinstance(first_message, AgentMessageChunk)
    assert isinstance(first_message.content, TextContentBlock)
    assert first_message.content.text == "I'll help you with that."

    tool_call = client.notifications[1].update
    assert isinstance(tool_call, ToolCallStart)
    assert tool_call.title == "Modifying configuration"
    assert tool_call.status == "pending"

    tool_update = client.notifications[2].update
    assert isinstance(tool_update, ToolCallProgress)
    assert tool_update.status == "completed"
    assert tool_update.raw_output == {"success": True}

    final_message = client.notifications[3].update
    assert isinstance(final_message, AgentMessageChunk)
    assert isinstance(final_message.content, TextContentBlock)
    assert final_message.content.text == "Done."

    assert len(client.permission_requests) == 1
    options = client.permission_requests[0].options
    assert [opt.option_id for opt in options] == ["allow", "reject"]

    assert agent.permission_response is not None
    assert isinstance(agent.permission_response.outcome, AllowedOutcome)
    assert agent.permission_response.outcome.option_id == "allow"


@pytest.mark.asyncio
async def test_spawn_agent_process_roundtrip(tmp_path):
    script = Path(__file__).parents[1] / "examples" / "echo_agent.py"
    assert script.exists()

    test_client = TestClient()

    async with spawn_agent_process(test_client, sys.executable, str(script)) as (client_conn, process):
        init = await client_conn.initialize(protocol_version=1)
        assert isinstance(init, InitializeResponse)
        session = await client_conn.new_session(mcp_servers=[], cwd=str(tmp_path))
        await client_conn.prompt(
            session_id=session.session_id,
            prompt=[TextContentBlock(type="text", text="hi spawn")],
        )

        # Wait for echo agent notification to arrive
        for _ in range(50):
            if test_client.notifications:
                break
            await asyncio.sleep(0.02)

        assert test_client.notifications

    assert process.returncode is not None


@pytest.mark.asyncio
async def test_connection_init_under_eager_task_factory(server):
    eager_task_factory = getattr(asyncio, "eager_task_factory", None)
    if eager_task_factory is None:
        pytest.skip("asyncio.eager_task_factory requires Python 3.12+")

    # Regression: under asyncio.eager_task_factory the receive loop runs synchronously
    # up to its first await inside Connection.__init__, so every attribute it reads
    # (i.e. the message transport) must be assigned before _tasks.create(_receive_loop()).
    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    loop.set_task_factory(eager_task_factory)
    try:
        conn = Connection(
            lambda method, params, is_notification: None,
            server.client_writer,
            server.client_reader,
            receive_timeout=0.5,
        )
    finally:
        loop.set_task_factory(previous_factory)

    async with conn:
        request = asyncio.create_task(conn.send_request("ping"))
        frame = json.loads(await asyncio.wait_for(server.server_reader.readline(), timeout=1))
        await _send_responses(server.server_writer, {"jsonrpc": "2.0", "id": frame["id"], "result": "pong"})
        assert await asyncio.wait_for(request, timeout=1) == "pong"


async def _response_handler(method: str, params: Any, is_notification: bool) -> None:
    return None


@pytest.mark.asyncio
async def test_listening_can_be_started_again_and_awaited(server) -> None:
    async with Connection(_response_handler, server.client_writer, server.client_reader) as conn:
        conn.start_listening()
        listener = asyncio.create_task(conn.main_loop())
        tasks: list[asyncio.Task[Any]] = []
        try:
            tasks, frames = await _start_response_requests(conn, server.server_reader)
            assert not listener.done()
            for frame in frames:
                await _send_responses(server.server_writer, {"jsonrpc": "2.0", "id": frame["id"], "result": "ok"})
            assert await asyncio.wait_for(asyncio.gather(*tasks), timeout=1) == ["ok", "ok"]
            await conn.close()
            await asyncio.wait_for(listener, timeout=1)
        finally:
            await _cleanup_response_requests(conn, tasks, listener)


async def _start_response_requests(
    conn: Connection, peer: asyncio.StreamReader
) -> tuple[list[asyncio.Task[Any]], list[dict[str, Any]]]:
    tasks = [asyncio.create_task(conn.send_request("probe", {"index": index})) for index in range(2)]
    frames = [json.loads(await asyncio.wait_for(peer.readline(), timeout=1)) for _ in tasks]
    assert [frame["id"] for frame in frames] == [0, 1]
    return tasks, frames


async def _send_responses(writer: asyncio.StreamWriter, *messages: dict[str, Any]) -> None:
    writer.write("".join(json.dumps(message) + "\n" for message in messages).encode())
    await writer.drain()


async def _cleanup_response_requests(
    conn: Connection, tasks: list[asyncio.Task[Any]], receive_loop: asyncio.Task[Any] | None = None
) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await conn.close()
    if receive_loop is not None:
        if not receive_loop.done():
            receive_loop.cancel()
        await asyncio.gather(receive_loop, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [["malformed"], "malformed", 7, True])
@pytest.mark.parametrize("manual", [False, True], ids=["supervised", "main_loop"])
async def test_bad_response_rejects_all_requests_before_close(server, error: Any, manual: bool) -> None:
    conn = Connection(_response_handler, server.client_writer, server.client_reader, listening=not manual)
    receive_loop = asyncio.create_task(conn.main_loop()) if manual else None
    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks, frames = await _start_response_requests(conn, server.server_reader)
        await _send_responses(server.server_writer, {"jsonrpc": "2.0", "id": frames[0]["id"], "error": error})
        done, pending = await asyncio.wait(tasks, timeout=1)
        # Observe automatic cleanup before close(), without cancelling requests on timeout.
        assert not pending, f"orphaned requests: {len(pending)}"
        assert len(done) == 2
        for task in tasks:
            assert isinstance(task.exception(), ConnectionError)
        if receive_loop is not None:
            with pytest.raises(AttributeError):
                await receive_loop
    finally:
        await _cleanup_response_requests(conn, tasks, receive_loop)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "value", "error"),
    [
        ({"result": {"value": 1}}, {"value": 1}, None),
        ({"result": None}, None, None),
        ({"result": False}, False, None),
        ({"result": "ok", "error": ["ignored"]}, "ok", None),
        ({}, None, None),
        ({"error": {"code": -32602, "message": "bad", "data": {"x": 1}}}, None, (-32602, "bad", {"x": 1})),
        *[({"error": item}, None, (-32603, "Error", None)) for item in [{}, [], "", 0, False, None]],
        ({"error": {"code": [], "message": "Error"}}, None, ([], "Error", None)),
    ],
)
async def test_response_compatibility(server, response: dict[str, Any], value: Any, error: Any) -> None:
    conn = Connection(_response_handler, server.client_writer, server.client_reader)
    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks, frames = await _start_response_requests(conn, server.server_reader)
        await _send_responses(
            server.server_writer,
            {"jsonrpc": "2.0", "id": frames[0]["id"], **response},
            {"jsonrpc": "2.0", "id": frames[1]["id"], "result": "survivor"},
        )
        _, pending = await asyncio.wait(tasks, timeout=1)
        assert not pending
        if error is None:
            assert tasks[0].result() == value
        else:
            exception = tasks[0].exception()
            assert isinstance(exception, RequestError)
            assert (exception.code, str(exception), exception.data) == error
        assert tasks[1].result() == "survivor"
    finally:
        await _cleanup_response_requests(conn, tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", [[], {}, True, 1.0, 999, "unknown", None])
@pytest.mark.parametrize("reply", [{"error": ["malformed"]}, {"result": "wrong request"}])
async def test_unknown_or_invalid_ids_cannot_settle_a_request(server, request_id: Any, reply: dict[str, Any]) -> None:
    conn = Connection(_response_handler, server.client_writer, server.client_reader)
    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks, _ = await _start_response_requests(conn, server.server_reader)
        await _send_responses(
            server.server_writer,
            {"jsonrpc": "2.0", "id": request_id, **reply},
            {"jsonrpc": "2.0", "id": 0, "result": "first"},
            {"jsonrpc": "2.0", "id": 1, "result": "second"},
        )
        _, pending = await asyncio.wait(tasks, timeout=1)
        assert not pending
        assert [task.result() for task in tasks] == ["first", "second"]
    finally:
        await _cleanup_response_requests(conn, tasks)


@pytest.mark.asyncio
async def test_cancelled_request_and_late_bad_response(server) -> None:
    conn = Connection(_response_handler, server.client_writer, server.client_reader)
    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks, _ = await _start_response_requests(conn, server.server_reader)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        cancel = json.loads(await asyncio.wait_for(server.server_reader.readline(), timeout=1))
        assert cancel["method"] == "$/cancel_request"
        assert cancel["params"] == {"requestId": 0}
        await _send_responses(
            server.server_writer,
            {"jsonrpc": "2.0", "id": 0, "error": ["malformed"]},
            {"jsonrpc": "2.0", "id": 1, "result": "survivor"},
        )
        _, pending = await asyncio.wait(tasks, timeout=1)
        assert not pending
        assert tasks[0].cancelled()
        assert tasks[1].result() == "survivor"
    finally:
        await _cleanup_response_requests(conn, tasks)


@pytest.mark.asyncio
async def test_duplicate_bad_response_is_ignored(server) -> None:
    conn = Connection(_response_handler, server.client_writer, server.client_reader)
    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks, _ = await _start_response_requests(conn, server.server_reader)
        await _send_responses(
            server.server_writer,
            {"jsonrpc": "2.0", "id": 0, "result": "first"},
            {"jsonrpc": "2.0", "id": 0, "error": ["malformed"]},
            {"jsonrpc": "2.0", "id": 1, "result": "second"},
        )
        _, pending = await asyncio.wait(tasks, timeout=1)
        assert not pending
        assert [task.result() for task in tasks] == ["first", "second"]
    finally:
        await _cleanup_response_requests(conn, tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["close", "eof"])
async def test_normal_shutdown_rejects_pending(server, action: str) -> None:
    conn = Connection(_response_handler, server.client_writer, server.client_reader)
    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks, _ = await _start_response_requests(conn, server.server_reader)
        if action == "close":
            await conn.close()
        else:
            server.server_writer.close()
            await server.server_writer.wait_closed()
        _, pending = await asyncio.wait(tasks, timeout=1)
        assert not pending
        assert all(isinstance(task.exception(), ConnectionError) for task in tasks)
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(conn.send_notification("after_shutdown"), timeout=1)
    finally:
        await _cleanup_response_requests(conn, tasks)

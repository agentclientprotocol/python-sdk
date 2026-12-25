"""End-to-end in-process loopback tests: Python client transport <-> ASGI server.

Boots the ASGI app under a real uvicorn server (httpx2's ASGITransport buffers
whole responses and cannot consume infinite SSE streams), then drives the full
ACP flow over both the Streamable HTTP and WebSocket transports.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from starlette.responses import StreamingResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from acp import RequestError, connect_to_agent
from acp._sse import parse_sse_stream
from acp.connection import StreamDirection, StreamEvent
from acp.http.asgi import create_asgi_app
from acp.http.client import create_http_stream
from acp.http.protocol import CONNECTION_ID_HEADER, CONTENT_TYPE_SSE, SESSION_ID_HEADER
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    ForkSessionResponse,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    RequestPermissionResponse,
    ResumeSessionResponse,
    TextContentBlock,
)
from acp.ws.client import create_websocket_stream
from tests.conftest import TestAgent, TestClient


class _LoopbackAgent(TestAgent):
    def __init__(self) -> None:
        super().__init__()
        self._conn: Any = None
        self.ask_permission = False

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int = 1, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(protocol_version=1)

    async def new_session(self, cwd: str | None = None, mcp_servers: Any = None, **kwargs: Any) -> NewSessionResponse:
        return NewSessionResponse(session_id="sess-loop")

    async def prompt(self, session_id: str, prompt: Any = None, **kwargs: Any) -> PromptResponse:
        await self._conn.session_update(
            session_id=session_id,
            update={"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hello"}},
        )
        if self.ask_permission:
            await self._conn.request_permission(
                session_id=session_id,
                tool_call={"toolCallId": "t1", "title": "run"},
                options=[{"optionId": "allow", "name": "Allow", "kind": "allow_once"}],
            )
        return PromptResponse(stop_reason="end_turn")


def _make_app(agent: _LoopbackAgent) -> Any:
    return create_asgi_app(lambda conn: agent)


class _CapturingClient(TestClient):
    def __init__(self) -> None:
        super().__init__()
        self.updates: list[Any] = []
        self.permission_requested = False

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append(update)

    async def request_permission(self, session_id: str, tool_call: Any, options: Any, **kwargs: Any):
        self.permission_requested = True
        return RequestPermissionResponse.model_validate({"outcome": {"outcome": "selected", "optionId": "allow"}})


# -- Streamable HTTP -----------------------------------------------------------


@pytest.mark.asyncio
async def test_http_loopback_initialize_and_new_session(serve_asgi) -> None:
    agent = _LoopbackAgent()
    server = await serve_asgi(_make_app(agent))
    transport = create_http_stream(server.http_url)
    conn = connect_to_agent(_CapturingClient(), transport)
    try:
        init = await asyncio.wait_for(conn.initialize(protocol_version=1), timeout=10)
        assert init.protocol_version == 1
        new = await asyncio.wait_for(conn.new_session(cwd=".", mcp_servers=[]), timeout=10)
        assert new.session_id == "sess-loop"
    finally:
        await conn.close()
        await transport.close()


@pytest.mark.asyncio
async def test_http_loopback_prompt_streams_and_permission(serve_asgi) -> None:
    agent = _LoopbackAgent()
    agent.ask_permission = True
    server = await serve_asgi(_make_app(agent))
    transport = create_http_stream(server.http_url)
    client = _CapturingClient()
    conn = connect_to_agent(client, transport)
    try:
        await asyncio.wait_for(conn.initialize(protocol_version=1), timeout=10)
        new = await asyncio.wait_for(conn.new_session(cwd=".", mcp_servers=[]), timeout=10)
        result = await asyncio.wait_for(conn.prompt(session_id=new.session_id, prompt=[]), timeout=10)
        assert result.stop_reason == "end_turn"
        await asyncio.sleep(0.2)
        assert client.updates, "expected a session/update notification over SSE"
        assert client.permission_requested, "expected a server->client permission request"
    finally:
        await conn.close()
        await transport.close()


def _end_first_session_sse_get(
    app: ASGIApp, session_id: bytes, opened: asyncio.Event, finish: asyncio.Event
) -> ASGIApp:
    async def body() -> AsyncIterator[bytes]:
        opened.set()
        yield b": open\n\n"
        await finish.wait()

    async def wrapped(scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["method"] == "GET"
            and dict(scope["headers"]).get(b"acp-session-id") == session_id
            and not opened.is_set()
        ):
            # Simulate an intermediary ending this GET while the agent continues
            # processing. The real ASGI server buffers the eventual response.
            await StreamingResponse(body(), media_type="text/event-stream")(scope, receive, send)
            return
        await app(scope, receive, send)

    return wrapped


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["load", "resume"])
async def test_http_session_eof_isolated_until_reattach(method: str, serve_asgi) -> None:
    stream_a_open = asyncio.Event()
    end_stream_a = asyncio.Event()
    finish_prompts = asyncio.Event()
    prompt_started = {session_id: asyncio.Event() for session_id in ("A", "B")}
    prompt_posted = {session_id: asyncio.Event() for session_id in prompt_started}
    posted_ids: dict[str, int] = {}
    late_response_seen = asyncio.Event()

    class Agent(TestAgent):
        sessions = iter(("A", "B"))

        async def new_session(self, **kwargs: Any) -> NewSessionResponse:
            return NewSessionResponse(session_id=next(self.sessions))

        async def resume_session(self, cwd: str, session_id: str, **kwargs: Any) -> ResumeSessionResponse:
            return ResumeSessionResponse()

        async def prompt(self, session_id: str, prompt: Any, **kwargs: Any) -> PromptResponse:
            original_a = session_id == "A" and not prompt_started["A"].is_set()
            prompt_started[session_id].set()
            await finish_prompts.wait()
            response = await super().prompt(session_id, prompt, **kwargs)
            return PromptResponse(stop_reason="max_tokens") if original_a else response

    def observe(event: StreamEvent) -> None:
        message = event.message
        if event.direction == StreamDirection.OUTGOING and message.get("method") == "session/prompt":
            session_id = message["params"]["sessionId"]
            posted_ids[session_id] = message["id"]
            prompt_posted[session_id].set()
        elif message.get("id") == posted_ids.get("A") and message.get("result") == {"stopReason": "max_tokens"}:
            late_response_seen.set()

    agent = Agent()
    app = _end_first_session_sse_get(create_asgi_app(lambda _: agent), b"A", stream_a_open, end_stream_a)
    server = await serve_asgi(app)
    conn = connect_to_agent(TestClient(), create_http_stream(server.http_url), observers=[observe])
    tasks: dict[str, asyncio.Task[PromptResponse]] = {}
    try:
        await asyncio.wait_for(conn.initialize(protocol_version=1), 5)
        for session_id, started in prompt_started.items():
            session = await asyncio.wait_for(conn.new_session(cwd=".", mcp_servers=[]), 5)
            assert session.session_id == session_id
            tasks[session_id] = asyncio.create_task(conn.prompt(session_id=session_id, prompt=[]))
            await asyncio.wait_for(started.wait(), 5)
            await asyncio.wait_for(prompt_posted[session_id].wait(), 5)
        await asyncio.wait_for(stream_a_open.wait(), 5)
        end_stream_a.set()

        with pytest.raises(RequestError, match="Session SSE stream closed") as error:
            await asyncio.wait_for(tasks["A"], 5)
        assert isinstance(error.value, RequestError)
        assert error.value.data == {"sessionId": "A"}
        with pytest.raises(RequestError, match="Session SSE stream closed"):
            await asyncio.wait_for(conn.prompt(session_id="A", prompt=[]), 5)
        # The agent's fork error still arrives over the connection stream.
        with pytest.raises(RequestError, match="Method not found"):
            await asyncio.wait_for(conn.fork_session(cwd=".", session_id="A"), 5)

        assert (await asyncio.wait_for(conn.list_sessions(), 5)).sessions == []
        finish_prompts.set()
        assert (await asyncio.wait_for(tasks["B"], 5)).stop_reason == "end_turn"

        reattach = conn.load_session if method == "load" else conn.resume_session
        await asyncio.wait_for(reattach(cwd=".", session_id="A"), 5)
        await asyncio.wait_for(late_response_seen.wait(), 5)
        assert (await asyncio.wait_for(conn.prompt(session_id="A", prompt=[]), 5)).stop_reason == "end_turn"
        assert [prompt.session_id for prompt in agent.prompts].count("A") == 2
    finally:
        end_stream_a.set()
        finish_prompts.set()
        await conn.close()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("first_id", "second_id"), [(1, "1"), (None, "None")], ids=["integer", "null"])
async def test_http_routes_responses_by_request_id_type(serve_asgi, first_id: int | None, second_id: str) -> None:
    release_first = asyncio.Event()

    class Agent(_LoopbackAgent):
        async def new_session(self, cwd: str | None = None, **kwargs: Any) -> NewSessionResponse:
            assert cwd is not None
            return NewSessionResponse(session_id=cwd)

        async def prompt(self, session_id: str, **kwargs: Any) -> PromptResponse:
            if session_id == "first":
                await release_first.wait()
                return PromptResponse(stop_reason="end_turn")
            return PromptResponse(stop_reason="max_tokens")

    url = (await serve_asgi(_make_app(Agent()))).http_url
    async with httpx2.AsyncClient(timeout=5, trust_env=False) as client:
        response = await client.post(
            url, json={"jsonrpc": "2.0", "id": first_id, "method": "initialize", "params": {"protocolVersion": 1}}
        )
        assert response.status_code == 200
        assert response.json()["id"] == first_id
        headers = {CONNECTION_ID_HEADER: response.headers[CONNECTION_ID_HEADER], "Accept": CONTENT_TYPE_SSE}
        received: asyncio.Queue[tuple[str | None, dict[str, Any]]] = asyncio.Queue()

        async def read_stream(session_id: str | None = None) -> None:
            stream_headers = headers if session_id is None else {**headers, SESSION_ID_HEADER: session_id}
            async with client.stream("GET", url, headers=stream_headers) as stream:
                assert stream.status_code == 200
                async for message in parse_sse_stream(stream.aiter_bytes()):
                    received.put_nowait((session_id, message))

        readers = [asyncio.create_task(read_stream())]
        try:
            for session_id in ("first", "second"):
                response = await client.post(
                    url,
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": session_id,
                        "method": "session/new",
                        "params": {"cwd": session_id, "mcpServers": []},
                    },
                )
                assert response.status_code == 202
                source, created = await asyncio.wait_for(received.get(), timeout=5)
                assert source is None
                assert created["result"]["sessionId"] == session_id
                readers.append(asyncio.create_task(read_stream(session_id)))

            for request_id, session_id in ((first_id, "first"), (second_id, "second")):
                response = await client.post(
                    url,
                    headers={**headers, SESSION_ID_HEADER: session_id},
                    json={
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": "session/prompt",
                        "params": {"sessionId": session_id, "prompt": []},
                    },
                )
                assert response.status_code == 202

            assert await asyncio.wait_for(received.get(), timeout=5) == (
                "second",
                {"jsonrpc": "2.0", "id": second_id, "result": {"stopReason": "max_tokens"}},
            )
            release_first.set()
            assert await asyncio.wait_for(received.get(), timeout=5) == (
                "first",
                {"jsonrpc": "2.0", "id": first_id, "result": {"stopReason": "end_turn"}},
            )
        finally:
            await client.delete(url, headers=headers)
            await asyncio.wait_for(asyncio.gather(*readers), timeout=5)


# -- WebSocket -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws_loopback_prompt_streams_and_permission(serve_asgi) -> None:
    agent = _LoopbackAgent()
    agent.ask_permission = True
    server = await serve_asgi(_make_app(agent))
    transport = await create_websocket_stream(server.ws_url)
    client = _CapturingClient()
    conn = connect_to_agent(client, transport)
    try:
        await asyncio.wait_for(conn.initialize(protocol_version=1), timeout=10)
        new = await asyncio.wait_for(conn.new_session(cwd=".", mcp_servers=[]), timeout=10)
        result = await asyncio.wait_for(conn.prompt(session_id=new.session_id, prompt=[]), timeout=10)
        assert result.stop_reason == "end_turn"
        await asyncio.sleep(0.2)
        assert client.updates, "expected a session/update notification over WS"
        assert client.permission_requested, "expected a server->client permission request"
    finally:
        await conn.close()
        await transport.close()


class _LoadingAgent(_LoopbackAgent):
    def __init__(self, history_size: int) -> None:
        super().__init__()
        self.history_size = history_size
        self.fail_load = False
        self.ask_permission = True

    async def initialize(self, protocol_version: int = 1, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(protocol_version=1, agent_capabilities=AgentCapabilities(load_session=True))

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> LoadSessionResponse:
        for i in range(self.history_size):
            await self._conn.session_update(
                session_id=session_id,
                update=AgentMessageChunk(content=TextContentBlock(text=f"history-{i}")),
            )
        if self.fail_load:
            raise RequestError(-32000, "load failed")
        return LoadSessionResponse()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["http", "ws"])
@pytest.mark.parametrize("history_size", [0, 1100])
async def test_load_session_replays_history_and_supports_prompt(protocol: str, history_size: int, serve_asgi) -> None:
    agent = _LoadingAgent(history_size)
    server = await serve_asgi(_make_app(agent))
    transport = (
        create_http_stream(server.http_url) if protocol == "http" else await create_websocket_stream(server.ws_url)
    )
    client = _CapturingClient()
    conn = connect_to_agent(client, transport)
    try:
        init = await conn.initialize(protocol_version=1)
        assert init.agent_capabilities.load_session
        # Load an existing ID without first calling session/new, then reload it.
        for _ in range(2):
            client.updates.clear()
            loaded = await asyncio.wait_for(conn.load_session(cwd="/", session_id="saved-session"), timeout=10)
            assert loaded == LoadSessionResponse()
            assert [update.content.text for update in client.updates] == [f"history-{i}" for i in range(history_size)]
            result = await asyncio.wait_for(conn.prompt(session_id="saved-session", prompt=[]), timeout=10)
            assert result.stop_reason == "end_turn"
            assert client.permission_requested
            assert client.updates[-1].content.text == "hello"
    finally:
        await conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["http", "ws"])
async def test_failed_load_can_retry_and_preserves_existing_session(protocol: str, serve_asgi) -> None:
    agent = _LoadingAgent(1)
    server = await serve_asgi(_make_app(agent))
    transport = (
        create_http_stream(server.http_url) if protocol == "http" else await create_websocket_stream(server.ws_url)
    )
    conn = connect_to_agent(_CapturingClient(), transport)
    try:
        await conn.initialize(protocol_version=1)
        agent.fail_load = True
        with pytest.raises(RequestError, match="load failed"):
            await asyncio.wait_for(conn.load_session(cwd="/", session_id="saved-session"), timeout=5)
        agent.fail_load = False
        agent.history_size = 0
        await asyncio.wait_for(conn.load_session(cwd="/", session_id="saved-session"), timeout=5)
        agent.fail_load = True
        with pytest.raises(RequestError, match="load failed"):
            await asyncio.wait_for(conn.load_session(cwd="/", session_id="saved-session"), timeout=5)
        result = await asyncio.wait_for(conn.prompt(session_id="saved-session", prompt=[]), timeout=5)
        assert result.stop_reason == "end_turn"
    finally:
        await conn.close()


class _ResumingAgent(_LoopbackAgent):
    def __init__(self) -> None:
        super().__init__()
        self.ask_permission = True
        self.fail_resume = False

    async def resume_session(self, cwd: str, session_id: str, **kwargs: Any) -> ResumeSessionResponse:
        if self.fail_resume:
            raise RequestError(-32000, "resume failed")
        return ResumeSessionResponse()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["http", "ws"])
async def test_resume_session_supports_prompt(protocol: str, serve_asgi) -> None:
    agent = _ResumingAgent()
    server = await serve_asgi(_make_app(agent))
    transport = (
        create_http_stream(server.http_url) if protocol == "http" else await create_websocket_stream(server.ws_url)
    )
    client = _CapturingClient()
    conn = connect_to_agent(client, transport)
    try:
        await conn.initialize(protocol_version=1)
        # A failed resume can be retried; the successful one attaches the session.
        agent.fail_resume = True
        with pytest.raises(RequestError, match="resume failed"):
            await asyncio.wait_for(conn.resume_session(cwd="/", session_id="saved-session"), timeout=5)
        agent.fail_resume = False
        resumed = await asyncio.wait_for(conn.resume_session(cwd="/", session_id="saved-session"), timeout=5)
        assert resumed == ResumeSessionResponse()
        result = await asyncio.wait_for(conn.prompt(session_id="saved-session", prompt=[]), timeout=5)
        assert result.stop_reason == "end_turn"
        assert client.permission_requested
        assert client.updates[-1].content.text == "hello"
    finally:
        await conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["http", "ws"])
async def test_asgi_app_supports_use_unstable_protocol(protocol: str, serve_asgi) -> None:
    class _UnstableAgent(_LoopbackAgent):
        async def fork_session(self, cwd: str, session_id: str, **kwargs: Any) -> ForkSessionResponse:
            return ForkSessionResponse(session_id=f"{session_id}-fork")

    agent = _UnstableAgent()
    server = await serve_asgi(create_asgi_app(lambda conn: agent, use_unstable_protocol=True))
    transport = (
        create_http_stream(server.http_url) if protocol == "http" else await create_websocket_stream(server.ws_url)
    )
    conn = connect_to_agent(_CapturingClient(), transport, use_unstable_protocol=True)
    try:
        await asyncio.wait_for(conn.initialize(protocol_version=1), timeout=10)
        new = await asyncio.wait_for(conn.new_session(cwd="/", mcp_servers=[]), timeout=10)
        forked = await asyncio.wait_for(conn.fork_session(cwd="/", session_id=new.session_id), timeout=10)
        assert forked.session_id == "sess-loop-fork"
    finally:
        await conn.close()
        await transport.close()


@pytest.mark.asyncio
async def test_websocket_client_accepts_messages_over_1mib(serve_asgi) -> None:
    payload = "x" * (1_200_000)

    class _LargeUpdateAgent(_LoopbackAgent):
        async def prompt(self, session_id: str, prompt: Any = None, **kwargs: Any) -> PromptResponse:
            await self._conn.session_update(
                session_id=session_id,
                update=AgentMessageChunk(content=TextContentBlock(text=payload)),
            )
            return PromptResponse(stop_reason="end_turn")

    server = await serve_asgi(_make_app(_LargeUpdateAgent()))
    transport = await create_websocket_stream(server.ws_url)
    client = _CapturingClient()
    conn = connect_to_agent(client, transport)
    try:
        await asyncio.wait_for(conn.initialize(protocol_version=1), timeout=10)
        new = await asyncio.wait_for(conn.new_session(cwd="/", mcp_servers=[]), timeout=10)
        result = await asyncio.wait_for(conn.prompt(session_id=new.session_id, prompt=[]), timeout=10)
        assert result.stop_reason == "end_turn"
        assert client.updates and len(client.updates[0].content.text) == len(payload)
    finally:
        await conn.close()
        await transport.close()

"""HTTP boundaries, mounting, and streaming cleanup of the Starlette app."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx2
import pytest
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.types import Message
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from acp.http.asgi import create_asgi_app
from acp.http.protocol import CONNECTION_ID_HEADER, SESSION_ID_HEADER
from acp.schema import NewSessionResponse
from tests.conftest import TestAgent

INITIALIZE = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "headers", "body", "status"),
    [
        ("POST", {"Content-Type": "text/plain"}, "{}", 415),
        ("POST", {"Content-Type": "application/json"}, "invalid", 400),
        ("POST", {"Content-Type": "application/json"}, "null", 400),
        ("POST", {"Content-Type": "application/json"}, "[]", 400),
        ("POST", {"Content-Type": "application/json"}, '[{"jsonrpc":"2.0","method":"probe","id":1}]', 501),
        ("GET", {"Accept": "application/json"}, "", 406),
        ("GET", {"Accept": "text/event-stream"}, "", 400),
        ("GET", {"Accept": "text/event-stream", CONNECTION_ID_HEADER: "unknown"}, "", 404),
        ("DELETE", {}, "", 400),
        ("DELETE", {CONNECTION_ID_HEADER: "unknown"}, "", 404),
    ],
)
async def test_http_errors(method: str, headers: dict[str, str], body: str, status: int) -> None:
    app = create_asgi_app(lambda conn: TestAgent())
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.request(method, "/acp", headers=headers, content=body)
        assert response.status_code == status
        assert "error" in response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ("invalid json", -32700),
        ("null", -32600),
        ("[]", -32600),
        ("{}", -32600),
        ("true", -32600),
        ("42", -32600),
        ('"text"', -32600),
    ],
)
async def test_invalid_post_returns_protocol_error_without_losing_connection(payload: str, code: int) -> None:
    app = create_asgi_app(lambda conn: TestAgent())
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client,
    ):
        initialized = await client.post("/acp", json=INITIALIZE)
        headers = {"Content-Type": "application/json", CONNECTION_ID_HEADER: initialized.headers[CONNECTION_ID_HEADER]}
        response = await client.post("/acp", content=payload, headers=headers)
        assert response.status_code == 400
        body = response.json()
        assert body["jsonrpc"] == "2.0" and body["id"] is None
        assert body["error"]["code"] == code
        assert (await client.delete("/acp", headers=headers)).status_code == 202


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["PUT", "OPTIONS"])
async def test_unsupported_methods_do_not_open_a_stream(method: str) -> None:
    app = create_asgi_app(lambda conn: TestAgent())
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.request(method, "/acp")
        assert response.status_code == 405
        assert "allow" in response.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("mounted", [False, True])
@pytest.mark.parametrize("endpoint", [None, "/rpc"])
async def test_direct_and_mounted_app_support_http_and_websocket(
    mounted: bool, endpoint: str | None, serve_asgi
) -> None:
    acp_app = (
        create_asgi_app(lambda conn: TestAgent())
        if endpoint is None
        else create_asgi_app(lambda conn: TestAgent(), path=endpoint)
    )
    assert isinstance(acp_app, Starlette)

    @asynccontextmanager
    async def lifespan(app: Starlette):
        async with acp_app.router.lifespan_context(acp_app):
            yield

    app = Starlette(routes=[Mount("/agents", app=acp_app)], lifespan=lifespan) if mounted else acp_app
    prefix = "/agents" if mounted else ""
    path = prefix + (endpoint or "/acp")
    server = await serve_asgi(app)
    async with httpx2.AsyncClient(base_url=f"http://{server.host}:{server.port}") as client:
        response = await client.post(path, json=INITIALIZE)
        assert response.status_code == 200
        assert response.json()["id"] == 0
        connection_id = response.headers[CONNECTION_ID_HEADER]
        deleted = await client.delete(path, headers={CONNECTION_ID_HEADER: connection_id})
        assert deleted.status_code == 202
        assert deleted.content == b""
        assert (await client.delete(path, headers={CONNECTION_ID_HEADER: connection_id})).status_code == 404

        async with connect(f"ws://{server.host}:{server.port}{path}") as websocket:
            assert websocket.response is not None
            assert CONNECTION_ID_HEADER in websocket.response.headers
            await websocket.send(json.dumps(INITIALIZE))
            response_body = await asyncio.wait_for(websocket.recv(), timeout=1)
            assert json.loads(response_body)["result"]["protocolVersion"] == 1

        wrong_path = prefix + ("/acp" if endpoint else "/other")
        for method in ("POST", "GET", "DELETE"):
            assert (await client.request(method, wrong_path, json=INITIALIZE)).status_code == 404
        with pytest.raises(InvalidStatus) as exc:
            async with connect(f"ws://{server.host}:{server.port}{wrong_path}"):
                pytest.fail("WebSocket connected outside the configured path")
        assert exc.value.response.status_code == 403


@pytest.mark.asyncio
async def test_lifespan_closes_http_connections() -> None:
    app = create_asgi_app(lambda conn: TestAgent())
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            response = await client.post("/acp", json=INITIALIZE)
            connection_id = response.headers[CONNECTION_ID_HEADER]
        response = await client.delete("/acp", headers={CONNECTION_ID_HEADER: connection_id})
        assert response.status_code == 404


@asynccontextmanager
async def _sse_get(
    app: Starlette,
    headers: dict[str, str],
    *,
    path: str = "/acp",
    pause_at: str | None = None,
    spec_version: str = "2.3",
) -> AsyncIterator[Callable[[], Awaitable[Message]]]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "method": "GET",
        "path": path,
        "root_path": "",
        "query_string": b"",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
    }
    disconnect = asyncio.Event()
    messages: asyncio.Queue[Message] = asyncio.Queue()

    async def receive() -> Message:
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        messages.put_nowait(message)
        if message["type"] == pause_at:
            await asyncio.Event().wait()

    async def next_message() -> Message:
        return await asyncio.wait_for(messages.get(), timeout=1)

    task = asyncio.create_task(app(scope, receive, send))
    try:
        yield next_message
    finally:
        disconnect.set()
        await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_overlapping_sse_gets_are_rejected_per_stream() -> None:
    class Agent(TestAgent):
        async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
            return NewSessionResponse(session_id=cwd)

    app = create_asgi_app(lambda conn: Agent())
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client,
        AsyncExitStack() as streams,
    ):
        initialized = await client.post("/acp", json=INITIALIZE)
        headers = {"Accept": "text/event-stream", CONNECTION_ID_HEADER: initialized.headers[CONNECTION_ID_HEADER]}
        connection = await streams.enter_async_context(_sse_get(app, headers))
        assert (await connection())["status"] == 200
        async with _sse_get(app, headers) as duplicate:
            assert (await duplicate())["status"] == 409
        head = await asyncio.wait_for(client.head("/acp", headers=headers), timeout=1)
        assert head.status_code == 200
        assert head.headers["content-type"].startswith("text/event-stream")
        assert not head.content

        for request_id, session_id in enumerate(("first", "second"), start=1):
            created = await client.post(
                "/acp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "session/new",
                    "params": {"cwd": session_id, "mcpServers": []},
                },
            )
            assert created.status_code == 202
            result = json.loads((await connection())["body"].removeprefix(b"data: "))
            assert result["result"]["sessionId"] == session_id

            session_headers = {**headers, SESSION_ID_HEADER: session_id}
            session = await streams.enter_async_context(_sse_get(app, session_headers))
            assert (await session())["status"] == 200
            async with _sse_get(app, session_headers) as duplicate:
                assert (await duplicate())["status"] == 409

            prompted = await client.post(
                "/acp",
                headers=session_headers,
                json={
                    "jsonrpc": "2.0",
                    "id": request_id + 2,
                    "method": "session/prompt",
                    "params": {"sessionId": session_id, "prompt": []},
                },
            )
            assert prompted.status_code == 202
            reply = json.loads((await session())["body"].removeprefix(b"data: "))
            assert reply["id"] == request_id + 2
            assert reply["result"]["stopReason"] == "end_turn"


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "spec_version"), [("/acp", "2.3"), ("/rpc", "2.3"), ("/acp", "2.4")])
@pytest.mark.parametrize("pause_at", [None, "http.response.start", "http.response.body"])
async def test_sse_disconnect_releases_reader_before_reopening(
    path: str, spec_version: str, pause_at: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    connections = []

    def factory(conn):
        connections.append(conn)
        return TestAgent()

    if pause_at == "http.response.body":
        # Suspend a keepalive send while the stream is also waiting on its queue.
        monkeypatch.setattr("acp.http.server.SSE_KEEPALIVE_INTERVAL_SECONDS", 0.01)

    app = create_asgi_app(factory, path=path)
    async with app.router.lifespan_context(app):
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(path, json=INITIALIZE)
        headers = {"Accept": "text/event-stream", CONNECTION_ID_HEADER: response.headers[CONNECTION_ID_HEADER]}
        async with _sse_get(app, headers, path=path, pause_at=pause_at, spec_version=spec_version) as first:
            assert (await first())["status"] == 200
            if pause_at == "http.response.start":
                # The original GET is still blocked in its header send.
                async with _sse_get(app, headers, path=path, spec_version=spec_version) as duplicate:
                    assert (await duplicate())["status"] == 409
            if pause_at == "http.response.body":
                assert (await first())["body"] == b": keepalive\n\n"

        # A stale reader must not consume output intended for the reopened GET.
        await connections[0].ext_notification("test", {"message": "after disconnect"})
        async with _sse_get(app, headers, path=path, spec_version=spec_version) as reopened:
            assert (await reopened())["status"] == 200
            frame = (await reopened())["body"]
            assert json.loads(frame.removeprefix(b"data: "))["params"] == {"message": "after disconnect"}

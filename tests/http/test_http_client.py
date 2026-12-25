"""Unit tests for the Streamable HTTP client transport (ported from http-stream.test.ts)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest

from acp import RequestError
from acp.connection import Connection, StreamDirection, StreamEvent
from acp.http.client import AcpHttpStatusError, create_http_stream
from acp.http.protocol import CONNECTION_ID_HEADER, CONTENT_TYPE_JSON, SESSION_ID_HEADER

CONN_ID = "conn-123"


class FakeServer:
    """A minimal in-memory Streamable HTTP server backed by httpx2.MockTransport."""

    def __init__(self) -> None:
        self.posts: list[dict[str, Any]] = []
        self.post_headers: list[dict[str, str]] = []
        self.deleted = False
        # Queues feeding the connection-scoped and session-scoped SSE streams.
        self.conn_stream: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.session_streams: dict[str, asyncio.Queue[bytes | None]] = {}

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            return self._handle_post(request)
        if request.method == "GET":
            return self._handle_get(request)
        if request.method == "DELETE":
            self.deleted = True
            return httpx2.Response(202)
        return httpx2.Response(405)

    def _handle_post(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.posts.append(body)
        self.post_headers.append({k.lower(): v for k, v in request.headers.items()})
        if body.get("method") == "initialize":
            return httpx2.Response(
                200,
                headers={CONNECTION_ID_HEADER: CONN_ID, "Content-Type": CONTENT_TYPE_JSON},
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": 1}},
            )
        return httpx2.Response(202)

    def _handle_get(self, request: httpx2.Request) -> httpx2.Response:
        session_id = request.headers.get(SESSION_ID_HEADER)
        if session_id is not None:
            queue = self.session_streams.setdefault(session_id, asyncio.Queue())
        else:
            queue = self.conn_stream

        async def body() -> Any:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    return
                yield chunk

        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_AsyncByteStream(body()))

    def push_conn(self, message: dict[str, Any]) -> None:
        self.conn_stream.put_nowait(f"data: {json.dumps(message)}\n\n".encode())

    def push_session(self, session_id: str, message: dict[str, Any]) -> None:
        queue = self.session_streams.setdefault(session_id, asyncio.Queue())
        queue.put_nowait(f"data: {json.dumps(message)}\n\n".encode())


class _AsyncByteStream(httpx2.AsyncByteStream):
    def __init__(self, iterator: Any) -> None:
        self._iterator = iterator

    async def __aiter__(self) -> Any:
        async for chunk in self._iterator:
            yield chunk


def _make_transport(server: FakeServer):
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(server.handler))
    return create_http_stream("http://testserver/acp", client=client), client


@pytest.mark.asyncio
async def test_initialize_posts_and_reads_connection_id() -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        # The initialize result is enqueued back for the core to correlate.
        result = await asyncio.wait_for(transport.receive(), timeout=1)
        assert result == {"jsonrpc": "2.0", "id": 0, "result": {"protocolVersion": 1}}
        assert server.posts[0]["method"] == "initialize"
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_initialize_failure_raises() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    transport = create_http_stream("http://testserver/acp", client=client)
    try:
        with pytest.raises(AcpHttpStatusError) as exc:
            await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        assert exc.value.status_code == 500  # type: ignore[attr-defined]
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_connection_scoped_sse_delivers_new_session_result() -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)  # drain initialize result
        # session/new POST returns 202; the result comes over the connection stream.
        await transport.send({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {}})
        await asyncio.sleep(0.05)
        server.push_conn({"jsonrpc": "2.0", "id": 1, "result": {"sessionId": "sess-1"}})
        msg = await asyncio.wait_for(transport.receive(), timeout=1)
        assert msg == {"jsonrpc": "2.0", "id": 1, "result": {"sessionId": "sess-1"}}
        assert any(p.get("method") == "session/new" for p in server.posts)
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"[]", b'[{"id":2}]', b'"text"', b"42", b"true", b"false", b"null"])
async def test_connection_scoped_sse_skips_non_object_json(payload: bytes) -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        await transport.send({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {}})
        server.conn_stream.put_nowait(b"data: " + payload + b"\n\n")
        response = {"jsonrpc": "2.0", "id": 1, "result": {"sessionId": "sess-1"}}
        server.push_conn(response)

        assert await asyncio.wait_for(transport.receive(), timeout=1) == response
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_rejected_protocol_error_does_not_discard_buffered_response() -> None:
    server = FakeServer()

    def handle(request: httpx2.Request) -> httpx2.Response:
        response = server.handler(request)
        if request.method == "POST" and "error" in json.loads(request.content):
            return httpx2.Response(503)
        return response

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        transport = create_http_stream("http://test/acp", client=client)
        try:
            await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
            await transport.receive()
            server.conn_stream.put_nowait(b"data: invalid json\n\n")
            response = {"jsonrpc": "2.0", "id": 1, "result": {"items": [], "value": None}}
            server.push_conn(response)
            server.conn_stream.put_nowait(None)
            assert await asyncio.wait_for(transport.receive(), timeout=1) == response
            assert await asyncio.wait_for(transport.receive(), timeout=1) is None
            assert server.posts[-1]["error"]["code"] == -32700
        finally:
            await transport.close()


@pytest.mark.asyncio
async def test_session_scoped_sse_opens_after_new_session() -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        await transport.send({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {}})
        await asyncio.sleep(0.05)
        server.push_conn({"jsonrpc": "2.0", "id": 1, "result": {"sessionId": "sess-1"}})
        await asyncio.wait_for(transport.receive(), timeout=1)  # session/new result
        # Give the client time to open the session-scoped stream.
        await asyncio.sleep(0.05)
        assert "sess-1" in server.session_streams
        # A session-scoped notification arrives on the merged feed.
        server.push_session("sess-1", {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "sess-1"}})
        msg = await asyncio.wait_for(transport.receive(), timeout=1)
        assert msg["method"] == "session/update"
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_session_scoped_post_sends_session_header() -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        await transport.send({"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": "sess-1"}})
        prompt_post = next(p for p in server.posts if p.get("method") == "session/prompt")
        assert prompt_post["params"]["sessionId"] == "sess-1"
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_close_deletes_connection() -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
    await asyncio.wait_for(transport.receive(), timeout=1)
    await transport.close()
    assert server.deleted is True
    # After close, receive() yields EOF.
    assert await asyncio.wait_for(transport.receive(), timeout=1) is None
    await client.aclose()


@pytest.mark.asyncio
async def test_post_error_status_raises() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            if body.get("method") == "initialize":
                return httpx2.Response(
                    200,
                    headers={CONNECTION_ID_HEADER: CONN_ID},
                    json={"jsonrpc": "2.0", "id": body["id"], "result": {}},
                )
            return httpx2.Response(404)
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    transport = create_http_stream("http://testserver/acp", client=client)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        with pytest.raises(AcpHttpStatusError) as exc:
            await transport.send({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {}})
        assert exc.value.status_code == 404  # type: ignore[attr-defined]
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"<html>not an ACP response</html>", b"{invalid"])
async def test_invalid_post_json_rejects_request_without_losing_connection(payload: bytes) -> None:
    server = FakeServer()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            message = json.loads(request.content)
            if message.get("method") == "broken":
                return httpx2.Response(200, content=payload)
            if message.get("method") == "after":
                return httpx2.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": "ok"})
        return server.handler(request)

    async def noop(method: str, params: Any, is_notification: bool) -> None:
        pass

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        transport = create_http_stream("http://testserver/acp", client=client)
        await transport.send({"jsonrpc": "2.0", "id": "init", "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)

        async with Connection(noop, transport) as connection:
            with pytest.raises(json.JSONDecodeError):
                await asyncio.wait_for(connection.send_request("broken", {}), timeout=1)
            assert await asyncio.wait_for(connection.send_request("after", {}), timeout=1) == "ok"


async def _noop(method: str, params: Any, is_notification: bool) -> None:
    pass


@asynccontextmanager
async def _session_connection(
    server: FakeServer, on_post: Callable[[dict[str, Any]], Awaitable[httpx2.Response | None]]
) -> AsyncIterator[Connection]:
    async def handle(request: httpx2.Request) -> httpx2.Response:
        response = server.handler(request)
        if request.method != "POST":
            return response
        message = server.posts[-1]
        if message["method"] == "session/new":
            server.push_conn({"jsonrpc": "2.0", "id": message["id"], "result": {"sessionId": "A"}})
        elif message["method"] != "initialize":
            override = await on_post(message)
            if override is not None:
                return override
        return response

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        transport = create_http_stream("http://test/acp", client=client)
        async with Connection(_noop, transport) as conn:
            await asyncio.wait_for(conn.send_request("initialize", {}), 1)
            await asyncio.wait_for(conn.send_request("session/new", {}), 1)
            yield conn


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "close"),
    [("session/prompt", False), ("session/prompt", True), ("session/resume", False), ("session/fork", True)],
)
async def test_http_connection_eof_interrupts_session_post(method: str, close: bool) -> None:
    server = FakeServer()
    posted = asyncio.Event()

    async def stall(message: dict[str, Any]) -> None:
        posted.set()
        await asyncio.Future()

    async with _session_connection(server, stall) as conn:
        request = asyncio.create_task(conn.send_request(method, {"sessionId": "A"}))
        try:
            await asyncio.wait_for(posted.wait(), 1)
            if close:
                await conn.close()
            else:
                server.conn_stream.put_nowait(None)
            with pytest.raises(ConnectionError, match="Connection closed"):
                await asyncio.wait_for(request, 1)
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)


@pytest.mark.asyncio
async def test_http_session_eof_during_eager_first_get() -> None:
    eager_factory = getattr(asyncio, "eager_task_factory", None)
    if eager_factory is None:
        pytest.skip("asyncio.eager_task_factory requires Python 3.12+")

    server = FakeServer()
    server.session_streams["B"] = asyncio.Queue()
    server.session_streams["B"].put_nowait(None)
    transport, client = _make_transport(server)
    async with client, Connection(_noop, transport) as conn:
        await asyncio.wait_for(conn.send_request("initialize", {}), 1)
        loop = asyncio.get_running_loop()
        previous_factory = loop.get_task_factory()
        loop.set_task_factory(eager_factory)
        try:
            with pytest.raises(RequestError, match="Session SSE stream closed"):
                await asyncio.wait_for(conn.send_request("session/delete", {"sessionId": "B"}), 1)
        finally:
            loop.set_task_factory(previous_factory)


@pytest.mark.asyncio
async def test_http_session_eof_after_resume_reply_keeps_session_detached() -> None:
    server = FakeServer()

    async def on_post(message: dict[str, Any]) -> None:
        if message["method"] == "session/resume":
            server.push_session("A", {"jsonrpc": "2.0", "id": message["id"], "result": {}})
        server.session_streams["A"].put_nowait(None)

    async with _session_connection(server, on_post) as conn:
        with pytest.raises(RequestError, match="Session SSE stream closed"):
            await asyncio.wait_for(conn.send_request("session/prompt", {"sessionId": "A"}), 1)
        assert await asyncio.wait_for(conn.send_request("session/resume", {"sessionId": "A", "cwd": "/"}), 1) == {}
        with pytest.raises(RequestError, match="Session SSE stream closed"):
            await asyncio.wait_for(conn.send_request("session/prompt", {"sessionId": "A"}), 1)
        assert [post["method"] for post in server.posts].count("session/prompt") == 1


@pytest.mark.asyncio
async def test_http_session_eof_preserves_completed_post_error() -> None:
    server = FakeServer()

    async def reject(message: dict[str, Any]) -> httpx2.Response:
        server.session_streams["A"].put_nowait(None)
        return httpx2.Response(403)

    async with _session_connection(server, reject) as conn:
        with pytest.raises(AcpHttpStatusError, match="HTTP 403"):
            await asyncio.wait_for(conn.send_request("session/prompt", {"sessionId": "A"}), 1)


@pytest.mark.asyncio
async def test_http_session_eof_during_post_and_cancelled_reattach() -> None:
    server = FakeServer()
    loads: asyncio.Queue[int] = asyncio.Queue()
    cancellations: asyncio.Queue[int] = asyncio.Queue()

    def observe(event: StreamEvent) -> None:
        if event.direction == StreamDirection.OUTGOING and event.message.get("method") == "session/load":
            loads.put_nowait(event.message["id"])

    async def on_post(message: dict[str, Any]) -> None:
        if message["method"] == "session/prompt":
            server.session_streams["A"].put_nowait(None)
            # EOF must settle the request even while the POST acknowledgement is stalled.
            await asyncio.Future()
        elif message["method"] == "$/cancel_request":
            cancellations.put_nowait(message["params"]["requestId"])
        elif message["method"] == "session/list":
            server.push_conn({"jsonrpc": "2.0", "id": message["id"], "result": {"sessions": []}})

    async with _session_connection(server, on_post) as conn:
        conn.add_observer(observe)
        with pytest.raises(RequestError, match="Session SSE stream closed"):
            await asyncio.wait_for(conn.send_request("session/prompt", {"sessionId": "A"}), 1)

        load = asyncio.create_task(conn.send_request("session/load", {"sessionId": "A", "cwd": "/"}))
        load_id = None
        try:
            load_id = await asyncio.wait_for(loads.get(), 1)
        finally:
            # Wake the reader before the cancelled task can run its cleanup.
            server.conn_stream.put_nowait(b": keepalive\n\n")
            load.cancel()
            if load_id is not None:
                # The response can race local cancellation before the cancellation POST.
                server.push_conn({"jsonrpc": "2.0", "id": load_id, "result": {"sessionId": "A"}})
            await asyncio.gather(load, return_exceptions=True)
        assert load.cancelled()
        assert await asyncio.wait_for(cancellations.get(), 1) == load_id

        # This connection-stream response follows the late load response.
        assert await asyncio.wait_for(conn.send_request("session/list", {}), 1) == {"sessions": []}
        with pytest.raises(RequestError, match="Session SSE stream closed"):
            await asyncio.wait_for(conn.send_request("session/prompt", {"sessionId": "A"}), 1)
        assert [post["method"] for post in server.posts].count("session/prompt") == 1


@pytest.mark.asyncio
async def test_http_session_eof_preserves_response_received_before_post_acknowledgement() -> None:
    server = FakeServer()

    async def reply(message: dict[str, Any]) -> None:
        server.push_session("A", {"jsonrpc": "2.0", "id": message["id"], "result": {"stopReason": "end_turn"}})
        server.session_streams["A"].put_nowait(None)
        await asyncio.Future()

    async with _session_connection(server, reply) as conn:
        result = await asyncio.wait_for(conn.send_request("session/prompt", {"sessionId": "A"}), 1)
        assert result == {"stopReason": "end_turn"}


@pytest.mark.asyncio
async def test_http_transport_wrapper_keeps_control_of_request_sending() -> None:
    server = FakeServer()

    def handle(request: httpx2.Request) -> httpx2.Response:
        response = server.handler(request)
        if request.method == "POST" and server.posts[-1]["method"] == "session/load":
            server.push_conn({"jsonrpc": "2.0", "id": server.posts[-1]["id"], "result": {}})
        return response

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        inner = create_http_stream("http://test/acp", client=client)

        class FilteredTransport:
            def __getattr__(self, name: str) -> Any:
                return getattr(inner, name)

            async def send(self, message: dict[str, Any]) -> None:
                if message.get("method") == "session/load":
                    raise RequestError.method_not_found("session/load")
                await inner.send(message)

            async def receive(self) -> dict[str, Any] | None:
                return await inner.receive()

            async def close(self) -> None:
                await inner.close()

        async with Connection(_noop, FilteredTransport()) as conn:
            await asyncio.wait_for(conn.send_request("initialize", {}), 1)
            with pytest.raises(RequestError, match="Method not found"):
                await asyncio.wait_for(conn.send_request("session/load", {"sessionId": "A", "cwd": "/"}), 1)
        assert [post["method"] for post in server.posts] == ["initialize"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [{}, None])
async def test_load_opens_session_stream_from_request_id(result: Any) -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        await transport.send({
            "jsonrpc": "2.0",
            "id": "load-1",
            "method": "session/load",
            "params": {"sessionId": "saved", "cwd": "/", "mcpServers": []},
        })
        replay = {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "saved"}}
        server.push_conn(replay)
        assert await asyncio.wait_for(transport.receive(), timeout=1) == replay
        await asyncio.sleep(0)
        assert "saved" not in server.session_streams

        # A standard load response carries no sessionId, including null results.
        response = {"jsonrpc": "2.0", "id": "load-1", "result": result}
        server.push_conn(response)
        assert await asyncio.wait_for(transport.receive(), timeout=1) == response
        live = {"jsonrpc": "2.0", "id": 2, "result": {"stopReason": "end_turn"}}
        server.push_session("saved", live)
        assert await asyncio.wait_for(transport.receive(), timeout=1) == live
    finally:
        await transport.close()
        await client.aclose()


class _StringId(str):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("load_id", "resume_id"),
    [(1, "1"), (None, "None"), (1, _StringId("1"))],
    ids=["integer", "null", "string-subclass"],
)
async def test_load_and_resume_open_their_own_session_streams(load_id: int | None, resume_id: str) -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        for method, request_id, session_id in (
            ("session/load", load_id, "loaded"),
            ("session/resume", resume_id, "resumed"),
        ):
            await transport.send({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": {"sessionId": session_id, "cwd": "/", "mcpServers": []},
            })
        # Omitting id must not replace the pending load with an explicit null id.
        await transport.send({
            "jsonrpc": "2.0",
            "method": "session/load",
            "params": {"sessionId": "without-id", "cwd": "/", "mcpServers": []},
        })
        for request_id, session_id in ((resume_id, "resumed"), (load_id, "loaded")):
            response = {"jsonrpc": "2.0", "id": request_id, "result": {}}
            server.push_conn(response)
            assert await asyncio.wait_for(transport.receive(), timeout=1) == response
            live = {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session_id}}
            server.push_session(session_id, live)
            assert await asyncio.wait_for(transport.receive(), timeout=1) == live
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"])
@pytest.mark.asyncio
async def test_connection_sse_accepts_standard_line_endings(line_ending: str) -> None:
    """A complete event is delivered while its connection remains open."""
    server = FakeServer()
    transport, client = _make_transport(server)
    message = {"jsonrpc": "2.0", "method": "_test/update", "params": {"text": "ready"}}
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        data = json.dumps(message)
        server.conn_stream.put_nowait(f"data: {data}{line_ending}{line_ending}".encode())
        assert await asyncio.wait_for(transport.receive(), timeout=1) == message
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.parametrize("layout", ["cr", "crlf-split", "mixed", "bytewise", "trailing-eof"])
@pytest.mark.asyncio
async def test_connection_sse_preserves_split_and_multiline_events(layout: str) -> None:
    """CRLF split across reads is one ending, including before a second data field."""
    server = FakeServer()
    transport, client = _make_transport(server)
    first = {"jsonrpc": "2.0", "method": "_test/update", "params": {"text": "\u4e2d\u6587\u0085\u2028"}}
    second = {"jsonrpc": "2.0", "method": "_test/done"}
    head = ': keepalive\nevent: message\ndata: {"jsonrpc":"2.0",'
    tail = 'data: "method":"_test/update","params":{"text":"\u4e2d\u6587\u0085\u2028"}}'
    last = "data: " + json.dumps(second)
    if layout == "cr":
        chunks = [(head + "\r" + tail + "\r\r" + last + "\r\r").encode()]
    elif layout == "crlf-split":
        chunks = [
            (head + "\r").encode(),
            b"",
            ("\n" + tail + "\r").encode(),
            b"\n\r",
            ("\n" + last + "\r").encode(),
            b"\n\r",
            b"\n",
        ]
    elif layout == "mixed":
        chunks = [(head + "\r" + tail + "\n\r\n" + last + "\r\r").encode()]
    elif layout == "trailing-eof":
        chunks = [(head + "\n" + tail + "\n\n" + last + "\n").encode(), None]
    else:
        # The byte-by-byte layout splits multibyte UTF-8 characters across reads.
        data = (head + "\r\n" + tail + "\r\r" + last + "\n\n").encode()
        chunks = [data[index : index + 1] for index in range(len(data))]
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)
        for chunk in chunks:
            server.conn_stream.put_nowait(chunk)
        assert await asyncio.wait_for(transport.receive(), timeout=1) == first
        assert await asyncio.wait_for(transport.receive(), timeout=1) == second
    finally:
        await transport.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_client_sends_session_header_for_all_session_params_and_responses() -> None:
    server = FakeServer()
    transport, client = _make_transport(server)
    try:
        await transport.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        await asyncio.wait_for(transport.receive(), timeout=1)

        # Requests with params.sessionId (including load, set_title, rewind, options) carry Acp-Session-Id.
        for request_id, method, params in (
            (1, "session/load", {"sessionId": "s-load", "cwd": "/", "mcpServers": []}),
            (2, "session/set_title", {"sessionId": "s-1", "title": "Hello"}),
            (3, "session/rewind", {"sessionId": "s-1", "cursorId": "c-1"}),
            (4, "session/options", {"cwd": "/", "sessionId": "s-1"}),
            (5, "session/options", {"cwd": "/"}),
            (99, "session/prompt", {"sessionId": "s-perm"}),
        ):
            await transport.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})

        posted = server.post_headers[1:]
        assert posted[0].get(SESSION_ID_HEADER.lower()) == "s-load"
        assert posted[1].get(SESSION_ID_HEADER.lower()) == "s-1"
        assert posted[2].get(SESSION_ID_HEADER.lower()) == "s-1"
        assert posted[3].get(SESSION_ID_HEADER.lower()) == "s-1"
        assert SESSION_ID_HEADER.lower() not in posted[4]

        # A client response to a session-scoped server request echoes Acp-Session-Id.
        perm_req = {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/request_permission",
            "params": {"sessionId": "s-perm", "toolCall": {"toolCallId": "t1"}, "options": []},
        }
        server.push_conn(perm_req)
        assert await asyncio.wait_for(transport.receive(), timeout=1) == perm_req
        server.session_streams["s-perm"].put_nowait(None)
        failure = await asyncio.wait_for(transport.receive(), timeout=1)
        assert failure is not None and failure["id"] == 99
        assert failure["error"]["data"] == {"sessionId": "s-perm"}

        await transport.send({"jsonrpc": "2.0", "id": 99, "result": {"outcome": {"outcome": "cancelled"}}})
        assert server.post_headers[-1].get(SESSION_ID_HEADER.lower()) == "s-perm"
    finally:
        await transport.close()
        await client.aclose()

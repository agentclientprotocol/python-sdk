"""Streamable HTTP connection management and ACP message routing.

:class:`AcpServer` owns a dictionary of active HTTP connections. For each
``initialize`` POST it mints a connection, binds an ``AgentSideConnection`` to an
HTTP transport, and returns an ``Acp-Connection-Id``. Subsequent
server→client messages produced by the agent are fanned out to the correct SSE
stream (connection-scoped or session-scoped) based on their ``sessionId`` /
correlated request id.

HTTP handlers return Starlette responses directly:

* :meth:`AcpServer.handle_post` — returns a Starlette response.
* :meth:`AcpServer.handle_get` — serves a connection or session SSE stream.
* :meth:`AcpServer.open_stream` — returns an async byte iterator of SSE frames.
* :meth:`AcpServer.handle_delete` — terminates a connection.

The Starlette application in :mod:`acp.http.asgi` supplies requests and streams.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

try:
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse, Response, StreamingResponse
except ImportError as exc:
    raise ImportError("The HTTP server requires the 'http' extra: pip install agent-client-protocol[http]") from exc

from .._jsonrpc import error_response, require_message_object
from .._sse import serialize_sse_event, serialize_sse_keepalive
from ..agent.connection import AgentSideConnection
from ..exceptions import RequestError
from ..meta import AGENT_METHODS
from .protocol import (
    _DRAIN_HEADER,
    CONNECTION_ID_HEADER,
    CONTENT_TYPE_SSE,
    SESSION_ATTACH_METHODS,
    _close_succeeded,
    is_initialize_request,
    is_response_message,
    message_id_key,
    method_requires_session_header,
    session_id_from_params,
    session_id_from_result,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from starlette.types import Receive, Scope, Send

    from ..experimental.negotiation import AgentProtocolConnection, AgentProtocolRouter
    from ..interfaces import Agent

__all__ = [
    "AcpServer",
    "AgentFactory",
    "OutboundStream",
]

AgentFactory = Callable[[AgentSideConnection], "Agent"]

# How long an idle SSE stream waits before emitting a keepalive comment. Kept in
# sync with the TypeScript reference (15s) so intermediaries do not time out an
# otherwise-healthy but quiet stream.
SSE_KEEPALIVE_INTERVAL_SECONDS = 15.0

# How long ``initialize`` waits for the agent's response before giving up. The
# response is returned synchronously in the HTTP body, so a hung agent must not
# block the POST forever.
INITIALIZE_TIMEOUT_SECONDS = 30.0


class OutboundStream:
    """A backpressure-aware buffer for server→client messages.

    Messages pushed before a subscriber attaches are buffered (bounded) and
    replayed when :meth:`iterate` is first awaited. When the buffer is full,
    :meth:`push` *awaits* until the consumer drains rather than dropping the
    message — dropping a JSON-RPC response would permanently hang the peer's
    pending request. Awaiting propagates backpressure up to the agent's message
    handlers, mirroring the ``ReadableStream`` backpressure in the TypeScript SDK.
    """

    def __init__(self, *, capacity: int = 1024) -> None:
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=capacity)
        self._closed = asyncio.Event()
        self._reader_attached = False
        self._draining = False
        self._pending = 0
        self._push_lock = asyncio.Lock()

    async def push(self, message: dict[str, Any]) -> None:
        self._pending += 1
        try:
            async with self._push_lock:
                await self._put(message)
        finally:
            self._complete()

    async def _put(self, message: dict[str, Any]) -> None:
        if self._closed.is_set():
            return
        putter = asyncio.ensure_future(self._queue.put(message))
        closed = asyncio.ensure_future(self._closed.wait())
        try:
            await asyncio.wait({putter, closed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # If the stream closed while we were blocked on a full queue, abandon
            # the put; otherwise ensure the close-waiter task is cleaned up.
            for task in (putter, closed):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

    def _complete(self) -> None:
        """Release one request or push, waking an idle reader after the last one."""
        self._pending -= 1
        if self._draining and not self._pending:
            self._try_put_sentinel()

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        # Guarantee the consumer observes EOF even if the buffer is full: make
        # room for the sentinel by dropping one buffered (tail) message, which is
        # acceptable during teardown.
        while not self._try_put_sentinel():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()

    def _try_put_sentinel(self) -> bool:
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            return False
        return True

    async def iterate(self) -> AsyncGenerator[dict[str, Any], None]:
        while not self._draining or self._pending or not self._queue.empty():
            message = await self._queue.get()
            if message is None:
                return
            yield message

    @contextlib.contextmanager
    def _reader_lease(self) -> Iterator[bool]:
        # The stream is event-loop-local, so checking and setting without an await is atomic.
        if self._reader_attached:
            yield False
            return
        self._reader_attached = True
        try:
            yield True
        finally:
            self._reader_attached = False

    async def _sse_frames(self) -> AsyncGenerator[bytes, None]:
        messages = self.iterate()
        pending: asyncio.Task[dict[str, Any]] | None = None
        try:
            while True:
                if pending is None:
                    pending = asyncio.ensure_future(messages.__anext__())
                done, _ = await asyncio.wait({pending}, timeout=SSE_KEEPALIVE_INTERVAL_SECONDS)
                if not done:
                    # Idle: emit a keepalive and keep awaiting the same message.
                    yield serialize_sse_keepalive()
                    continue
                try:
                    message = pending.result()
                except StopAsyncIteration:
                    return
                finally:
                    pending = None
                yield serialize_sse_event(message)
        finally:
            if pending is not None:
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending
            await messages.aclose()


class _SseResponse(StreamingResponse):
    def __init__(self, stream: OutboundStream, *, on_close: Callable[[], None] | None = None) -> None:
        self._stream = stream
        self._on_close = on_close
        self._frames = stream._sse_frames()
        super().__init__(self._frames, media_type=CONTENT_TYPE_SSE, headers={"Cache-Control": "no-cache"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["method"] == "HEAD":
            await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
            await send({"type": "http.response.body", "body": b""})
            return

        # Own the lease around the ASGI response so it is held before the headers and
        # released even if sending the headers is cancelled before iteration starts.
        with self._stream._reader_lease() as acquired:
            if not acquired:
                await JSONResponse({"error": "SSE stream already has a reader"}, status_code=409)(scope, receive, send)
                return
            try:
                async with contextlib.aclosing(self._frames):
                    await self._stream_until_disconnect(receive, send)
            finally:
                if self._on_close is not None:
                    self._on_close()

    async def _stream_until_disconnect(self, receive: Receive, send: Send) -> None:
        # Listen even on ASGI 2.4+, where Starlette only notices disconnects on send.
        streaming = asyncio.create_task(self.stream_response(send))
        disconnect = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait((streaming, disconnect), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except OSError as error:
            raise ClientDisconnect() from error
        finally:
            streaming.cancel()
            disconnect.cancel()
            await asyncio.gather(streaming, disconnect, return_exceptions=True)


@dataclass
class _SessionRoute:
    session_id: str
    stream: OutboundStream
    close: bool


class _HttpTransport:
    """Receive POST messages and route agent output directly to HTTP/SSE.

    Only initialize returns in a POST body. New-session responses use the
    connection stream; later responses follow their request's session route.
    Requests and notifications from the agent carry their own sessionId.
    """

    def __init__(self, initialize_id: Any, *, supports_drain: bool = False) -> None:
        self.supports_drain = supports_drain
        self._initialize_id = message_id_key(initialize_id)
        self.initialize_response: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._incoming: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._closed = False
        self.connection_stream = OutboundStream()
        self.session_streams: dict[str, OutboundStream] = {}
        self._pending_routes: dict[str, _SessionRoute] = {}
        self._draining: set[OutboundStream] = set()
        self._relays: set[asyncio.Task[None]] = set()
        # Pending session/load and session/resume requests, keyed by request id.
        self._pending_loads: dict[str, str] = {}
        self._provisional_sessions: set[str] = set()
        self._unconfirmed_get_sessions: set[str] = set()

    def _current_stream(self, session_id: str) -> OutboundStream | None:
        stream = self.session_streams.get(session_id)
        if stream is not None and stream._draining and stream._reader_attached:
            del self.session_streams[session_id]
            self._draining.add(stream)
            return None
        return stream

    def get_or_create_session_stream(self, session_id: str) -> OutboundStream:
        stream = self._current_stream(session_id)
        if stream is not None:
            return stream
        stream = OutboundStream()
        self.session_streams[session_id] = stream
        self._unconfirmed_get_sessions.add(session_id)
        return stream

    def release_stream(self, session_id: str, stream: OutboundStream) -> None:
        if stream._draining:
            if self.session_streams.get(session_id) is stream:
                del self.session_streams[session_id]
            if not self._closed and (stream._pending or not stream._queue.empty()):
                self._draining.add(stream)
                relay = asyncio.create_task(self._relay_replies(stream))
                self._relays.add(relay)
                relay.add_done_callback(self._relays.discard)
            else:
                self._draining.discard(stream)
            return
        if self.session_streams.get(session_id) is not stream:
            return
        if session_id in self._unconfirmed_get_sessions and session_id not in self._pending_loads.values():
            self._unconfirmed_get_sessions.discard(session_id)
            del self.session_streams[session_id]
            stream.close()

    async def _relay_replies(self, stream: OutboundStream) -> None:
        """Finish a disconnected session reader's drain on the connection stream."""
        try:
            async for message in stream.iterate():
                await self.connection_stream.push(message)
        finally:
            self._draining.discard(stream)

    async def receive(self) -> dict[str, Any] | None:
        return await self._incoming.get()

    async def send(self, message: dict[str, Any]) -> None:
        if self._closed:
            raise ConnectionError("Transport closed")
        session_id = session_id_from_params(message.get("params"))
        if is_response_message(message):
            key = message_id_key(message["id"])
            if key == self._initialize_id and not self.initialize_response.done():
                self.initialize_response.set_result(message)
                return
            route = self._pending_routes.pop(key, None)
            if route is not None:
                await self._send_session_reply(message, route)
                return
            self._route_response(message, key)
            await self.connection_stream.push(message)
            return
        # Replay and load/resume responses share the connection stream, including on
        # reload. This preserves replay order and never waits for a session GET.
        if session_id in self._pending_loads.values():
            session_id = None
        if session_id is not None:
            self._unconfirmed_get_sessions.discard(session_id)
        stream = (
            self.session_streams.get(session_id, self.connection_stream)
            if session_id is not None
            else self.connection_stream
        )
        await stream.push(message)

    async def _send_session_reply(self, message: dict[str, Any], route: _SessionRoute) -> None:
        session_id, stream = route.session_id, route.stream
        if self.session_streams.get(session_id) is stream:
            if route.close and _close_succeeded(message):
                stream._draining = True
                self._unconfirmed_get_sessions.discard(session_id)
                self._current_stream(session_id)
            elif "result" in message:
                self._unconfirmed_get_sessions.discard(session_id)
        try:
            replaying = session_id in self._pending_loads.values() and not stream._draining
            destination = self.connection_stream if stream._closed.is_set() or replaying else stream
            await destination.push(message)
        finally:
            stream._complete()

    def _route_response(self, message: dict[str, Any], key: str) -> None:
        loaded = self._pending_loads.pop(key, None)
        if loaded is not None:
            if "result" in message:
                self._provisional_sessions.discard(loaded)
                self._unconfirmed_get_sessions.discard(loaded)
            elif loaded in self._provisional_sessions and loaded not in self._pending_loads.values():
                self._provisional_sessions.remove(loaded)
                self._unconfirmed_get_sessions.discard(loaded)
                stream = self.session_streams.pop(loaded, None)
                if stream is not None:
                    stream.close()
            return
        established = session_id_from_result(message.get("result"))
        if established is not None:
            self.session_streams.setdefault(established, OutboundStream())
            self._provisional_sessions.discard(established)
            self._unconfirmed_get_sessions.discard(established)

    async def deliver_to_agent(self, message: dict[str, Any], *, drain: bool = False) -> None:
        if self._closed:
            raise ConnectionError("Transport closed")
        if "id" in message and "method" in message:
            session_id = session_id_from_params(message.get("params"))
            if session_id is not None:
                key = message_id_key(message["id"])
                if message["method"] in SESSION_ATTACH_METHODS:
                    self._pending_loads[key] = session_id
                    if self._current_stream(session_id) is None:
                        # Allow clients to open a GET as soon as replay starts.
                        self.session_streams[session_id] = OutboundStream()
                        self._provisional_sessions.add(session_id)
                elif message["method"] != AGENT_METHODS["session_fork"]:
                    # A fork names its source, not the destination for its reply.
                    close = message["method"] == AGENT_METHODS["session_close"]
                    unconfirmed_close = close and self.supports_drain and not drain
                    stream = self._current_stream(session_id)
                    if stream is not None and not stream._draining and not unconfirmed_close:
                        stream._pending += 1
                        self._pending_routes[key] = _SessionRoute(session_id, stream, close and drain)
        self._incoming.put_nowait(dict(message))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._incoming.put_nowait(None)
        self.initialize_response.cancel()
        self._pending_routes.clear()
        self._pending_loads.clear()
        self._provisional_sessions.clear()
        self._unconfirmed_get_sessions.clear()
        self.connection_stream.close()
        for stream in (*self.session_streams.values(), *self._draining):
            stream.close()
        self.session_streams.clear()
        self._draining.clear()
        if self._relays:
            await asyncio.gather(*self._relays)


class AcpServer:
    """Manage ACP HTTP connections and return Starlette responses.

    Open SSE session streams (including streams pre-opened before ``session/load``
    or ``session/resume`` completes) are backed by active HTTP requests and
    released immediately when the client disconnects. Limit concurrent open HTTP
    requests in the embedding ASGI server or reverse proxy.

    Args:
        agent_factory: Called once per connection with the bound
            ``AgentSideConnection`` to produce a per-connection ``Agent``.
    """

    def __init__(
        self,
        agent_factory: AgentFactory | AgentProtocolRouter,
        *,
        use_unstable_protocol: bool = False,
    ) -> None:
        self.agent_factory = agent_factory
        self._use_unstable_protocol = use_unstable_protocol
        self._connections: dict[str, tuple[AgentSideConnection | AgentProtocolConnection, _HttpTransport]] = {}

    def _connect(self, transport: _HttpTransport) -> AgentSideConnection | AgentProtocolConnection:
        """Bind one agent (v1) or protocol router (v1/v2) to a transport."""
        from ..experimental.negotiation import AgentProtocolRouter

        if isinstance(self.agent_factory, AgentProtocolRouter):
            return self.agent_factory.connect(transport)
        return AgentSideConnection(
            self.agent_factory,
            transport,
            use_unstable_protocol=self._use_unstable_protocol,
        )

    # -- POST ---------------------------------------------------------------

    async def handle_post(
        self,
        message: Any,
        *,
        content_type: str | None,
        connection_id: str | None,
        session_id: str | None,
    ) -> Response:
        return await self._handle_post(
            message, content_type=content_type, connection_id=connection_id, session_id=session_id, drain=False
        )

    async def _handle_post(
        self,
        message: Any,
        *,
        content_type: str | None,
        connection_id: str | None,
        session_id: str | None,
        drain: bool,
    ) -> Response:
        if content_type is None or not content_type.lower().startswith("application/json"):
            return JSONResponse({"error": "Content-Type must be application/json"}, status_code=415)
        try:
            message = require_message_object(message)
        except RequestError as error:
            return JSONResponse(error_response(error), status_code=400)
        if message is None:
            return JSONResponse({"error": "Batch requests are not supported"}, status_code=501)

        if is_initialize_request(message):
            return await self._handle_initialize(message, drain=drain)

        if connection_id is None:
            return JSONResponse({"error": "Missing connection id"}, status_code=400)
        connection = self._connections.get(connection_id)
        if connection is None:
            return JSONResponse({"error": "Unknown connection id"}, status_code=404)
        _, transport = connection

        method = message.get("method")
        params_session_id = session_id_from_params(message.get("params"))
        if session_id is not None and params_session_id is not None and session_id != params_session_id:
            return JSONResponse({"error": "Mismatched session id header"}, status_code=400)
        if method_requires_session_header(method) and session_id is None:
            return JSONResponse({"error": "Missing session id header"}, status_code=400)

        drain = drain and transport.supports_drain
        await transport.deliver_to_agent(message, drain=drain)
        return Response(status_code=202)

    async def _handle_initialize(self, message: dict[str, Any], *, drain: bool) -> Response:
        connection_id = uuid.uuid4().hex
        transport = _HttpTransport(message["id"], supports_drain=drain)
        conn = self._connect(transport)
        self._connections[connection_id] = (conn, transport)
        # Deliver initialize to the agent and await its response so we can return
        # the 200 body synchronously (initialize is the one blocking POST). If the
        # agent never responds (timeout) or errors, tear the just-created
        # connection down instead of leaking its agent connection.
        try:
            await transport.deliver_to_agent(message)
            response = await asyncio.wait_for(transport.initialize_response, timeout=INITIALIZE_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            await self.handle_delete(connection_id=connection_id)
            return JSONResponse({"error": "initialize timed out"}, status_code=504)
        except Exception:
            await self.handle_delete(connection_id=connection_id)
            return JSONResponse({"error": "initialize failed"}, status_code=500)
        except asyncio.CancelledError:
            await self.handle_delete(connection_id=connection_id)
            raise
        headers = {CONNECTION_ID_HEADER: connection_id}
        if drain:
            headers[_DRAIN_HEADER] = "1"
        return JSONResponse(response, headers=headers)

    # -- GET / SSE ----------------------------------------------------------

    def validate_stream(self, *, connection_id: str | None, session_id: str | None) -> Response | None:
        """Validate the connection and session IDs. Returns an error response, or None if OK."""
        if connection_id is None:
            return JSONResponse({"error": "Missing connection id"}, status_code=400)
        if connection_id not in self._connections:
            return JSONResponse({"error": "Unknown connection id"}, status_code=404)
        return None

    def handle_get(self, *, connection_id: str | None, session_id: str | None) -> Response:
        """Build the ASGI response for a connection- or session-scoped SSE request."""
        if connection_id is None:
            return JSONResponse({"error": "Missing connection id"}, status_code=400)
        connection = self._connections.get(connection_id)
        if connection is None:
            return JSONResponse({"error": "Unknown connection id"}, status_code=404)
        _, transport = connection
        if session_id is None:
            return _SseResponse(transport.connection_stream)
        stream = transport.get_or_create_session_stream(session_id)
        return _SseResponse(stream, on_close=lambda: transport.release_stream(session_id, stream))

    async def open_stream(
        self,
        *,
        connection_id: str,
        session_id: str | None,
    ) -> AsyncGenerator[bytes, None]:
        """Yield SSE byte frames for a connection- or session-scoped stream.

        Emits a keepalive comment whenever the stream is idle for longer than
        :data:`SSE_KEEPALIVE_INTERVAL_SECONDS` so that idle-timeout intermediaries
        (proxies, load balancers) do not close an otherwise-healthy stream.

        Raises :exc:`RuntimeError` if another reader is already attached.
        """
        connection = self._connections.get(connection_id)
        if connection is None:
            return
        _, transport = connection
        if session_id is not None:
            stream = transport.get_or_create_session_stream(session_id)
        else:
            stream = transport.connection_stream
        with stream._reader_lease() as acquired:
            if not acquired:
                raise RuntimeError("SSE stream already has a reader")
            try:
                async with contextlib.aclosing(stream._sse_frames()) as frames:
                    async for frame in frames:
                        yield frame
            finally:
                if session_id is not None:
                    transport.release_stream(session_id, stream)

    # -- DELETE -------------------------------------------------------------

    async def handle_delete(self, *, connection_id: str | None) -> Response:
        if connection_id is None:
            return JSONResponse({"error": "Missing connection id"}, status_code=400)
        connection = self._connections.pop(connection_id, None)
        if connection is None:
            return JSONResponse({"error": "Unknown connection id"}, status_code=404)
        conn, _ = connection
        await conn.close()
        return Response(status_code=202)

    async def close(self) -> None:
        for connection_id in list(self._connections):
            await self.handle_delete(connection_id=connection_id)

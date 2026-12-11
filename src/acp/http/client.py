"""Streamable HTTP client transport (port of #155 ``http-stream.ts``, minus retry).

``create_http_stream(url, ...)`` returns a :class:`~acp._transport.Transport`
that can be handed to :func:`acp.connect_to_agent`.  The flow:

* The first message MUST be ``initialize``: POSTed as ``application/json``,
  expecting ``200 OK`` + an ``Acp-Connection-Id`` response header.  The JSON body
  is enqueued back into ``receive()`` so the core correlates it by ``id``.
* Subsequent messages are POSTed with the connection id (+ session id header for
  session-scoped methods) and return ``202 Accepted``.
* After ``initialize`` the client opens the connection-scoped SSE stream (GET);
  when it sees a new ``sessionId`` it opens that session-scoped SSE stream too.
* Server→client messages arrive on those SSE streams, merged into one
  ``receive()`` feed.  Order is preserved within a stream, interleaved across.
* When a session stream ends, its pending requests fail. The caller can
  reattach the session with ``session/load`` or ``session/resume``.
  A connection stream ending surfaces end-of-stream to the connection.
* ``close()`` aborts in-flight streams and DELETEs the connection.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .._jsonrpc import error_response
from .._sse import parse_sse_stream
from .._transport import _RequestLifecycleTransport
from ..exceptions import RequestError
from .protocol import (
    CONNECTION_ID_HEADER,
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_SSE,
    SESSION_ATTACH_METHODS,
    SESSION_ID_HEADER,
    is_initialize_request,
    is_response_message,
    method_requires_session_header,
    session_id_from_message,
    session_id_from_params,
)

try:
    import httpx2
except ImportError as exc:  # pragma: no cover - exercised via import guard message
    msg = "The Streamable HTTP transport requires the 'http' extra: pip install agent-client-protocol[http]"
    raise ImportError(msg) from exc

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from .._transport import Transport

__all__ = ["AcpHttpStatusError", "create_http_stream"]

_EOF = object()


def _request_id(value: Any) -> int | str | None:
    # Keep the wire ID's type, just as Connection does when matching responses.
    if isinstance(value, int | str) and not isinstance(value, bool):
        return value
    return None


def _session_stream_error(session_id: str) -> RequestError:
    return RequestError(-32603, "Session SSE stream closed", {"sessionId": session_id})


@dataclass
class _SessionRequest:
    session_id: str
    post: asyncio.Task[None] | None
    stream_closed: bool = False
    response_received: bool = False


@dataclass
class _SessionAttachment:
    session_id: str
    managed_by_connection: bool
    received_result: bool | None = None


class AcpHttpStatusError(RuntimeError):
    """Raised when an HTTP request returns an unexpected status code."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class _HttpStreamTransport(_RequestLifecycleTransport):
    """Streamable HTTP client transport implementing the :class:`Transport` protocol."""

    def __init__(
        self,
        url: str,
        *,
        client: httpx2.AsyncClient,
        owns_client: bool,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._url = url
        self._client = client
        self._owns_client = owns_client
        self._extra_headers = dict(headers or {})
        self._connection_id: str | None = None
        self._closed = False
        self._inbox: asyncio.Queue[Any] = asyncio.Queue()
        self._stream_tasks: set[asyncio.Task[None]] = set()
        self._session_streams: set[str] = set()
        self._detached_sessions: set[str] = set()
        self._pending_session_requests: dict[int | str, _SessionRequest] = {}
        # Pending session/load and session/resume requests, keyed by request id.
        self._pending_loads: dict[int | str, _SessionAttachment] = {}

    # -- Transport protocol -------------------------------------------------

    async def send(self, message: dict[str, Any]) -> None:
        await self._send_message(message, managed_by_connection=False)

    async def _send_local_request(self, message: dict[str, Any]) -> None:
        await self._send_message(message, managed_by_connection=True)

    async def _send_message(self, message: dict[str, Any], *, managed_by_connection: bool) -> None:
        if self._closed:
            raise ConnectionError("Transport closed")
        if is_initialize_request(message):
            await self._send_initialize(message)
            return
        method = message.get("method")
        request_id = _request_id(message.get("id"))
        session_id = session_id_from_params(message.get("params"))
        if request_id is None or session_id is None or method is None:
            await self._send_post(message)
            return
        if method not in SESSION_ATTACH_METHODS:
            await self._send_session_request(message, request_id, session_id)
            return

        self._pending_loads[request_id] = _SessionAttachment(session_id, managed_by_connection)
        try:
            await self._send_post(message)
        except BaseException:
            self._pending_loads.pop(request_id, None)
            raise

    async def receive(self) -> dict[str, Any] | None:
        item = await self._inbox.get()
        if item is _EOF:
            return None
        return item

    def _on_request_finished(self, request_id: int | str, *, succeeded: bool) -> None:
        self._pending_session_requests.pop(request_id, None)
        attachment = self._pending_loads.pop(request_id, None)
        if succeeded and attachment is not None and attachment.received_result:
            self._detached_sessions.discard(attachment.session_id)
            self._open_stream(session_id=attachment.session_id)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pending_loads.clear()
        self._pending_session_requests.clear()
        self._detached_sessions.clear()
        self._session_streams.clear()
        for task in list(self._stream_tasks):
            task.cancel()
        for task in list(self._stream_tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._stream_tasks.clear()
        if self._connection_id is not None:
            with contextlib.suppress(Exception):
                await self._client.request(
                    "DELETE",
                    self._url,
                    headers={CONNECTION_ID_HEADER: self._connection_id, **self._extra_headers},
                )
        if self._owns_client:
            with contextlib.suppress(Exception):
                await self._client.aclose()
        self._inbox.put_nowait(_EOF)

    # -- Internals ----------------------------------------------------------

    async def _send_initialize(self, message: dict[str, Any]) -> None:
        headers = {"Content-Type": CONTENT_TYPE_JSON, **self._extra_headers}
        response = await self._client.post(self._url, json=message, headers=headers)
        if response.status_code != 200:
            raise AcpHttpStatusError(response.status_code, "initialize failed")
        connection_id = response.headers.get(CONNECTION_ID_HEADER)
        if not connection_id:
            raise AcpHttpStatusError(response.status_code, f"missing {CONNECTION_ID_HEADER} header")
        self._connection_id = connection_id
        body = response.json()
        # Enqueue the initialize result so the core correlates it by id.
        self._inbox.put_nowait(body)
        # Open the connection-scoped SSE stream.
        self._open_stream(session_id=None)

    async def _send_session_request(self, message: dict[str, Any], request_id: int | str, session_id: str) -> None:
        if session_id in self._detached_sessions:
            raise _session_stream_error(session_id)
        post = asyncio.create_task(self._send_post(message))
        pending = _SessionRequest(session_id, post)
        self._pending_session_requests[request_id] = pending
        try:
            # A child task lets EOF interrupt a stalled POST without cancelling
            # the caller. Waiting on it separately distinguishes caller cancellation.
            await asyncio.wait({post})
            if pending.stream_closed:
                await asyncio.gather(post, return_exceptions=True)
            else:
                post.result()
        except BaseException:
            self._pending_session_requests.pop(request_id, None)
            post.cancel()
            await asyncio.gather(post, return_exceptions=True)
            raise
        finally:
            pending.post = None
            if pending.response_received:
                self._pending_session_requests.pop(request_id, None)
        if pending.stream_closed and not pending.response_received:
            raise _session_stream_error(session_id)

    async def _send_post(self, message: dict[str, Any]) -> None:
        if self._connection_id is None:
            raise ConnectionError("Cannot send before initialize established a connection id")
        headers = {"Content-Type": CONTENT_TYPE_JSON, CONNECTION_ID_HEADER: self._connection_id, **self._extra_headers}
        method = message.get("method")
        session_id = session_id_from_message(message)
        if method_requires_session_header(method) and session_id is not None:
            headers[SESSION_ID_HEADER] = session_id
        response = await self._client.post(self._url, json=message, headers=headers)
        if response.status_code not in (200, 202):
            raise AcpHttpStatusError(response.status_code, f"POST {method} failed")
        # Some servers may answer initialize-like 200 bodies; for 200 with a body enqueue it.
        if response.status_code == 200 and response.content:
            self._handle_incoming(response.json())

    def _open_stream(self, *, session_id: str | None) -> None:
        if self._closed:
            return
        if session_id is not None:
            if session_id in self._session_streams or session_id in self._detached_sessions:
                return
            self._session_streams.add(session_id)
        task = asyncio.ensure_future(self._consume_stream(session_id=session_id))
        self._stream_tasks.add(task)
        task.add_done_callback(self._stream_tasks.discard)

    async def _consume_stream(self, *, session_id: str | None) -> None:
        if self._connection_id is None:
            return
        headers = {
            "Accept": CONTENT_TYPE_SSE,
            CONNECTION_ID_HEADER: self._connection_id,
            **self._extra_headers,
        }
        if session_id is not None:
            headers[SESSION_ID_HEADER] = session_id
        try:
            async with self._client.stream("GET", self._url, headers=headers) as response:
                if response.status_code != 200:
                    return
                async for event in parse_sse_stream(_aiter_raw(response), on_error=self._send_protocol_error):
                    self._handle_incoming(event)
        except (httpx2.HTTPError, asyncio.CancelledError):
            return
        finally:
            self._on_stream_closed(session_id)

    def _on_stream_closed(self, session_id: str | None) -> None:
        if self._closed:
            return
        if session_id is None:
            self._pending_loads.clear()
            self._pending_session_requests.clear()
            self._inbox.put_nowait(_EOF)
            return

        self._session_streams.discard(session_id)
        self._detached_sessions.add(session_id)
        for request_id, pending in list(self._pending_session_requests.items()):
            if pending.session_id != session_id:
                continue
            del self._pending_session_requests[request_id]
            if pending.post is not None:
                pending.stream_closed = True
                pending.post.cancel()
            else:
                self._inbox.put_nowait({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": _session_stream_error(session_id).to_error_obj(),
                })

    async def _send_protocol_error(self, error: RequestError) -> None:
        with contextlib.suppress(ConnectionError, httpx2.HTTPError, AcpHttpStatusError):
            await self.send(error_response(error))

    def _handle_incoming(self, message: dict[str, Any]) -> None:
        # Load and resume responses may omit sessionId; the ID is in the request.
        if is_response_message(message):
            request_id = _request_id(message.get("id"))
            if request_id is not None:
                pending = self._pending_session_requests.get(request_id)
                if pending is not None and pending.post is not None:
                    # Keep the POST interruptible until its acknowledgment arrives.
                    pending.response_received = True
                else:
                    self._pending_session_requests.pop(request_id, None)
                attachment = self._pending_loads.get(request_id)
                if attachment is not None and attachment.received_result is None:
                    attachment.received_result = "result" in message
                    # Connection completes the attachment after accepting the response.
                    # A raw Transport consumer has no separate request lifecycle.
                    if not attachment.managed_by_connection:
                        self._on_request_finished(request_id, succeeded=attachment.received_result)
        session_id = session_id_from_message(message)
        # Replay stays on the connection stream until load succeeds. Avoid
        # opening a session GET that a failed load would immediately tear down.
        if session_id is not None and not any(load.session_id == session_id for load in self._pending_loads.values()):
            self._open_stream(session_id=session_id)
        self._inbox.put_nowait(message)


async def _aiter_raw(response: httpx2.Response) -> AsyncIterator[bytes]:
    async for chunk in response.aiter_bytes():
        yield chunk


def create_http_stream(
    url: str,
    *,
    client: httpx2.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
) -> Transport:
    """Create a Streamable HTTP client :class:`Transport`.

    Args:
        url: The ACP endpoint URL (e.g. ``https://host/acp``).
        client: An optional pre-configured ``httpx2.AsyncClient``.  If omitted, an
            HTTP/2-enabled client with a cookie jar is created and owned by the
            transport (closed on ``close()``).
        headers: Extra headers sent on every request.

    Returns:
        A :class:`Transport` usable with :func:`acp.connect_to_agent`.
    """
    owns_client = client is None
    if client is None:
        # SSE GET streams are long-lived, so disable read timeouts by default.
        client = httpx2.AsyncClient(http2=True, timeout=httpx2.Timeout(None))
    return _HttpStreamTransport(url, client=client, owns_client=owns_client, headers=headers)

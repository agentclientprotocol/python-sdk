from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from ._transport import NdjsonTransport, Transport, _RequestLifecycleTransport
from .exceptions import RequestError
from .meta import PROTOCOL_METHODS
from .task import MessageSender, TaskSupervisor
from .telemetry import span_context

_logger = logging.getLogger(__name__)

JsonValue = Any
MethodHandler = Callable[[str, JsonValue | None, bool], Awaitable[JsonValue | None]]


__all__ = ["Connection", "JsonValue", "MethodHandler", "StreamDirection", "StreamEvent"]


class StreamDirection(str, Enum):
    INCOMING = "incoming"
    OUTGOING = "outgoing"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    direction: StreamDirection
    message: dict[str, Any]


StreamObserver = Callable[[StreamEvent], Awaitable[None] | None]

_CANCEL_REQUEST_METHOD = PROTOCOL_METHODS["cancel_request"]


def _is_request_id(value: Any) -> bool:
    """Whether ``value`` is a JSON-RPC ``RequestId``: ``null``, an integer or a string."""
    return value is None or isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


class Connection:
    """Minimal JSON-RPC 2.0 connection over newline-delimited JSON frames."""

    def __init__(
        self,
        handler: MethodHandler,
        writer: asyncio.StreamWriter | Transport,
        reader: asyncio.StreamReader | None = None,
        *,
        observers: list[StreamObserver] | None = None,
        listening: bool = True,
        receive_timeout: float | None = None,
    ) -> None:
        self._handler = handler
        self._next_request_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._incoming: dict[Any, asyncio.Task[Any]] = {}
        self._tasks = TaskSupervisor(source="acp.Connection")
        self._tasks.add_error_handler(self._on_task_error)
        self._closed = False
        self._disconnected = False
        # Two construction forms:
        #   * message-level: ``Connection(handler, transport)`` (reader omitted)
        #   * byte-level:    ``Connection(handler, writer, reader)`` (stdio path)
        # We discriminate on ``reader`` rather than ``isinstance(writer, Transport)``
        # because a runtime-checkable Protocol would spuriously match duck-typed
        # test doubles (e.g. ``MagicMock``).
        if reader is None:
            self._transport: Transport = cast("Transport", writer)
        else:
            sender = MessageSender(cast("asyncio.StreamWriter", writer))
            self._transport = NdjsonTransport(reader, sender, receive_timeout=receive_timeout)
        self._observers: list[StreamObserver] = list(observers or [])
        self._recv_task: asyncio.Task[Any] | None = None
        self._recv_done = asyncio.Event()
        if listening:
            self.start_listening()

    def start_listening(self) -> None:
        """Start the background receive loop."""
        if self._closed or self._recv_task is not None:
            return
        self._recv_task = self._tasks.create(
            self._receive_loop(),
            name="acp.Connection.receive",
            on_error=self._on_receive_error,
        )
        # Also wake listeners if the receiver fails or is cancelled before EOF.
        self._recv_task.add_done_callback(lambda _: self._recv_done.set())

    async def close(self) -> None:
        """Stop receiving and cancel other in-flight tasks.

        A handler or async observer can await close itself. That calling task
        is allowed to return; no response is guaranteed after transport closure.
        """
        if self._closed:
            return
        self._closed = True
        self._reject_all_outgoing(ConnectionError("Connection closed"))
        try:
            await self._transport.close()
        finally:
            await self._tasks.shutdown()

    async def main_loop(self) -> None:
        """Start or join the connection's single receive loop."""
        self.start_listening()
        if self._recv_task is None:
            return
        try:
            # Cancelling a listener must not cancel the shared receiver.
            await self._recv_done.wait()
            self._recv_task.result()
        except asyncio.CancelledError:
            # Match the receive loop's normal return on cancellation, including
            # when close() cancels the receiver before its first step.
            return

    async def __aenter__(self) -> Connection:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    def add_observer(self, observer: StreamObserver) -> None:
        """Register a callback that receives every raw JSON-RPC message."""
        self._observers.append(observer)

    async def send_request(self, method: str, params: JsonValue | None = None) -> Any:
        self._raise_if_unavailable()
        request_id = self._next_request_id
        self._next_request_id += 1
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        transport = self._transport
        lifecycle = transport if isinstance(transport, _RequestLifecycleTransport) else None
        succeeded = False
        try:
            if lifecycle is None:
                await transport.send(payload)
            else:
                await lifecycle._send_local_request(payload)
            self._notify_observers(StreamDirection.OUTGOING, payload)
            result = await future
            succeeded = True
        except BaseException as exc:
            still_pending = self._pending.pop(request_id, None) is not None
            future.cancel()
            if isinstance(exc, asyncio.CancelledError) and still_pending:
                # The request may already be on the wire; ask the peer to stop working on it.
                self._send_cancel_request(request_id)
            raise
        finally:
            if lifecycle is not None:
                lifecycle._on_request_finished(request_id, succeeded=succeeded)
        return result

    async def send_notification(self, method: str, params: JsonValue | None = None) -> None:
        self._raise_if_unavailable()
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        await self._transport.send(payload)
        self._notify_observers(StreamDirection.OUTGOING, payload)

    async def _receive_loop(self) -> None:
        try:
            # An eager task factory can run buffered callbacks inline before
            # start_listening() registers the receiver with the supervisor.
            if self._recv_task is None:
                await asyncio.sleep(0)
            while True:
                message = await self._transport.receive()
                if message is None:
                    break
                self._notify_observers(StreamDirection.INCOMING, message)
                self._process_message(message)
        except asyncio.CancelledError:
            return
        except asyncio.TimeoutError:
            raise RequestError.internal_error({"details": "Agent timeout"}) from None
        self._disconnect()
        # Signal EOF here, not one callback later: run_agent needs to start
        # closing stdio before queued responses can fill an unread pipe.
        self._recv_done.set()

    def _process_message(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        has_id = "id" in message
        if method == _CANCEL_REQUEST_METHOD and not has_id:
            self._cancel_incoming(message.get("params"))
            return
        if method is not None:  # this is a request or notification
            # {"jsonrpc": "2.0", "id": 1, "method": "foo", "params": {...}}  # request
            # {"jsonrpc": "2.0", "method": "foo", "params: {...}}  # notification
            if not has_id:
                self._tasks.create(self._run_notification(message), name="acp.Connection.notification")
                return
            # The handler gets its own task so ``$/cancel_request`` can cancel it, even before it
            # starts, without also cancelling delivery of the response the peer still expects.
            handler = self._tasks.create(self._execute_request(message), name="acp.Connection.request")
            self._track_incoming(message["id"], handler)
            self._tasks.create(self._run_request(message, handler), name="acp.Connection.response")
            return
        if has_id:  # this is a response, {"id", "result" | "error"}
            self._handle_response(message)

    def _notify_observers(self, direction: StreamDirection, message: dict[str, Any]) -> None:
        if not self._observers:
            return
        snapshot = copy.deepcopy(message)
        event = StreamEvent(direction, snapshot)
        for observer in list(self._observers):
            try:
                result = observer(event)
            except Exception:
                _logger.exception("Stream observer failed", exc_info=True)
                continue
            if inspect.isawaitable(result):
                self._tasks.create(
                    result,
                    name=f"acp.Connection.observer.{direction.value}",
                    on_error=self._on_observer_error,
                )

    def _on_observer_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        _logger.exception("Stream observer coroutine failed", exc_info=exc)

    def _track_incoming(self, request_id: Any, task: asyncio.Task[Any]) -> None:
        # A ``$/cancel_request`` can only name a valid request id, and Python would alias an invalid
        # one such as ``true`` or ``1.0`` with the integer ``1``.
        if not _is_request_id(request_id):
            return
        self._incoming[request_id] = task

        def _forget(done: asyncio.Task[Any]) -> None:
            if self._incoming.get(request_id) is done:
                del self._incoming[request_id]

        task.add_done_callback(_forget)

    def _cancel_incoming(self, params: Any) -> None:
        # ``requestId`` is required and may be ``null``, so a missing one must not match a ``null`` id.
        if not isinstance(params, dict) or "requestId" not in params:
            return
        request_id = params["requestId"]
        if not _is_request_id(request_id):
            return
        # Unknown or already finished requests are ignored, as the protocol allows.
        task = self._incoming.get(request_id)
        if task is not None:
            task.cancel()

    def _send_cancel_request(self, request_id: int) -> None:
        if self._closed or self._disconnected:
            return
        self._tasks.create(
            self.send_notification(_CANCEL_REQUEST_METHOD, {"requestId": request_id}),
            name="acp.Connection.cancel_request",
            on_error=self._on_cancel_request_error,
        )

    def _on_cancel_request_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        _logger.debug("Failed to send %s", _CANCEL_REQUEST_METHOD, exc_info=exc)

    async def _run_request(
        self, message: dict[str, Any], handler: asyncio.Future[dict[str, Any]] | None = None
    ) -> None:
        if handler is None:
            handler = self._tasks.create(self._execute_request(message), name="acp.Connection.request")
        # Unlike ``await handler``, ``asyncio.wait`` does not re-raise the handler's cancellation, and
        # ``$/cancel_request`` only targets the handler, so only ``close()`` can abandon the response.
        await asyncio.wait({handler})
        if handler.cancelled():
            # Cancelled by ``$/cancel_request`` or from inside the handler.
            payload = {"jsonrpc": "2.0", "id": message["id"], "error": RequestError.request_cancelled().to_error_obj()}
        else:
            payload = handler.result()
        try:
            await self._transport.send(payload)
        except ConnectionError:
            if self._closed or self._disconnected:
                # The connection went away while the handler was running; nobody can receive it.
                _logger.debug("Dropping response for request %r: connection closed", message["id"])
                return
            raise
        self._notify_observers(StreamDirection.OUTGOING, payload)

    async def _execute_request(self, message: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        method = message["method"]
        with span_context(
            "acp.request",
            attributes={"method": method},
        ):
            try:
                result = await self._handler(method, message.get("params"), False)
                if isinstance(result, BaseModel):
                    result = result.model_dump(
                        mode="json",
                        by_alias=True,
                        exclude_none=True,
                        exclude_unset=True,
                    )
                payload["result"] = result if result is not None else None
            except RequestError as exc:
                payload["error"] = exc.to_error_obj()
            except ValidationError as exc:
                payload["error"] = RequestError.invalid_params({
                    "errors": exc.errors(include_context=False, include_input=False)
                }).to_error_obj()
            except Exception as exc:
                _logger.exception(
                    "Unhandled error while handling request method=%s",
                    method,
                    exc_info=exc,
                )
                try:
                    data = json.loads(str(exc))
                except Exception:
                    data = {"details": str(exc)}
                payload["error"] = RequestError.internal_error(data).to_error_obj()
        return payload

    async def _run_notification(self, message: dict[str, Any]) -> None:
        method = message["method"]
        with span_context("acp.notification", attributes={"method": method}):
            try:
                await self._handler(method, message.get("params"), True)
            except Exception as exc:
                _logger.exception(
                    "Unhandled error while handling notification method=%s",
                    method,
                    exc_info=exc,
                )

    def _handle_response(self, message: dict[str, Any]) -> None:
        request_id = message["id"]
        # A response can only answer a request this side sent, so its id must be a valid
        # ``RequestId``. An unhashable one would raise on the lookup below and escape the
        # receive loop, and Python would alias an invalid one such as ``true`` or ``1.0``
        # with the integer ``1`` -- the same aliasing ``_track_incoming`` guards against.
        if not _is_request_id(request_id):
            return
        future = self._pending.get(request_id)
        if future is None:
            return
        # Keep the request tracked until its response has been settled.
        if not future.done():
            if "result" in message:
                future.set_result(message.get("result"))
            elif "error" in message:
                error_obj = message.get("error") or {}
                future.set_exception(
                    RequestError(
                        error_obj.get("code", -32603), error_obj.get("message", "Error"), error_obj.get("data")
                    )
                )
            else:
                future.set_result(None)
        self._pending.pop(request_id, None)

    def _on_receive_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        _logger.exception("Receive loop failed", exc_info=exc)
        self._disconnect()

    def _on_task_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        _logger.exception("Background task failed", exc_info=exc)

    def _disconnect(self) -> None:
        if self._disconnected:
            return
        self._disconnected = True
        self._reject_all_outgoing(ConnectionError("Connection closed"))

    def _reject_all_outgoing(self, error: BaseException) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for future in pending:
            if not future.done():
                future.set_exception(error)

    def _raise_if_unavailable(self) -> None:
        if self._disconnected or self._closed:
            raise ConnectionError("Connection closed")

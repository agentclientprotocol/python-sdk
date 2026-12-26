"""Session stream lifetime across close, late replies and reattachment."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from typing import Any

import pytest

import acp
from acp import RequestError, schema
from acp.connection import StreamDirection, StreamEvent
from acp.experimental import AgentProtocolRouter, v2
from acp.http import create_http_stream
from acp.http.asgi import create_asgi_app
from acp.http.protocol import _DRAIN_HEADER
from acp.http.server import OutboundStream, _HttpTransport


class _Client:
    def __init__(self) -> None:
        self.inserted: list[str] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if isinstance(update, v2.schema.UserMessageUpdate):
            self.inserted.append(update.message_id)


class _Agent:
    def __init__(self, version: int) -> None:
        self.schema: Any = schema if version == 1 else v2.schema
        self.sessions = iter("ABCD")
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.close_error = 0
        self.close_rejected = asyncio.Event()
        self.fail_resume = False
        self.cancelled = asyncio.Event()
        self.inserted = False

    def on_connect(self, connection: Any) -> None:
        self.connection = connection

    async def initialize(self, protocol_version: int, **kwargs: Any) -> Any:
        if protocol_version == 2:
            return v2.schema.InitializeResponse(
                protocol_version=2, info=v2.schema.Implementation(name="agent", version="1")
            )
        caps = schema.SessionCapabilities(
            close=schema.SessionCloseCapabilities(), list=schema.SessionListCapabilities()
        )
        return schema.InitializeResponse(
            protocol_version=1,
            agent_capabilities=schema.AgentCapabilities(load_session=True, session_capabilities=caps),
        )

    async def new_session(self, **kwargs: Any) -> Any:
        return self.schema.NewSessionResponse(session_id=next(self.sessions))

    async def list_sessions(self, **kwargs: Any) -> Any:
        return self.schema.ListSessionsResponse(sessions=[])

    async def cancel(self, **kwargs: Any) -> None:
        self.cancelled.set()

    cancel_session = cancel

    async def delete_session(self, **kwargs: Any) -> Any:
        return self.schema.DeleteSessionResponse()

    async def close_session(self, session_id: str, **kwargs: Any) -> Any:
        if self.close_error:
            self.close_rejected.set()
            raise RequestError(self.close_error, "close rejected")
        if self.inserted:
            await self.connection.session_update(session_id, v2.schema.IdleSessionStateUpdate(stop_reason="cancelled"))
        return self.schema.CloseSessionResponse()

    async def load_session(self, **kwargs: Any) -> schema.LoadSessionResponse:
        return schema.LoadSessionResponse()

    async def resume_session(self, **kwargs: Any) -> v2.schema.ResumeSessionResponse:
        if self.fail_resume:
            self.entered.set()
            await self.release.wait()
            raise RequestError.request_cancelled()
        return v2.schema.ResumeSessionResponse()

    async def prompt(self, session_id: str, prompt: Any, **kwargs: Any) -> Any:
        text = prompt[0].text
        if self.schema is v2.schema and text == "old":
            self.inserted = True
            await self.connection.session_update(
                session_id, v2.schema.UserMessageUpdate(message_id="old", content=prompt)
            )
            await self.connection.session_update(session_id, v2.schema.RunningSessionStateUpdate())
        if session_id == "A":
            self.entered.set()
            await self.release.wait()
        if text == "held":
            raise RequestError.request_cancelled()
        if self.schema is schema:
            return schema.PromptResponse(stop_reason="cancelled" if text == "old" else "end_turn")
        return v2.schema.PromptResponse(message_id=text)


class _Loopback:
    def __init__(self, version: int) -> None:
        self.version = version
        self.agent: Any = _Agent(version)
        self.client = _Client()
        router = AgentProtocolRouter(v1=lambda conn: self.agent, v2=lambda conn: self.agent)
        self.app = create_asgi_app(router)
        self.active: Counter[str] = Counter()
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.ended: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.eof = asyncio.Event()
        self.release_eof = asyncio.Event()
        self.release_eof.set()
        self.statuses: list[int] = []
        self.replies: Counter[Any] = Counter()
        self.strip = ""
        self.ack = asyncio.Event()
        self.ack.set()
        self.reply = asyncio.Event()
        self.release_reply = asyncio.Event()
        self.release_reply.set()

    @staticmethod
    def _strip_header(event):
        event["headers"] = [(key, value) for key, value in event["headers"] if key != _DRAIN_HEADER.lower().encode()]

    def observe(self, event: StreamEvent) -> None:
        if event.direction == StreamDirection.INCOMING and "id" in event.message and "method" not in event.message:
            self.replies[event.message["id"]] += 1

    async def _post(self, scope, receive, send) -> None:
        if self.strip == "request" or (
            self.strip in {"confirm", "both"} and b"acp-session-id" in dict(scope["headers"])
        ):
            self._strip_header(scope)

        async def confirm(event):
            if event["type"] == "http.response.start":
                if self.strip == "response" or (self.strip in {"ack", "both"} and event["status"] == 202):
                    self._strip_header(event)
                if event["status"] == 202:
                    await self.ack.wait()
            await send(event)

        await self.app(scope, receive, confirm)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("method") == "POST":
            return await self._post(scope, receive, send)
        if scope.get("method") != "GET":
            return await self.app(scope, receive, send)
        sid = dict(scope["headers"]).get(b"acp-session-id", b"connection").decode()
        self.active[sid] += 1

        async def capture(event):
            if event["type"] == "http.response.start":
                self.statuses.append(event["status"])
                self.started[sid].set()
            elif sid == "A" and not event.get("more_body"):
                self.eof.set()
                await self.release_eof.wait()
            elif sid == "A" and event.get("body", b"").startswith(b"data:"):
                self.reply.set()
                await self.release_reply.wait()
            await send(event)

        try:
            await self.app(scope, receive, capture)
        finally:
            self.active.subtract([sid])
            self.ended[sid].set()

    @asynccontextmanager
    async def connect(self, serve_asgi):
        server = await serve_asgi(self)
        self.transport: Any = create_http_stream(server.http_url)
        sdk: Any = acp if self.version == 1 else v2
        options = {} if self.version == 1 else {"info": v2.schema.Implementation(name="client", version="1")}
        async with sdk.connect_to_agent(self.client, self.transport, observers=[self.observe]) as conn:
            await conn.initialize(self.version, **options)
            await asyncio.wait_for(self.started["connection"].wait(), 5)
            self.remote = self.agent.connection._conn._transport
            try:
                yield conn
            finally:
                self.ack.set()
                self.release_reply.set()
                self.agent.release.set()
                self.release_eof.set()

    async def open(self, conn, sid: str) -> asyncio.Task[None]:
        readers = self.transport._stream_tasks.copy()
        assert (await conn.new_session(cwd="/")).session_id == sid
        await asyncio.wait_for(self.started[sid].wait(), 5)
        (reader,) = self.transport._stream_tasks - readers
        return reader

    async def prompt(self, conn, sid="A", text="new"):
        return await asyncio.wait_for(conn.prompt(sid, [self.agent.schema.TextContentBlock(text=text)]), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [1, 2])
async def test_close_releases_session_streams(serve_asgi, version: int) -> None:
    loopback = _Loopback(version)
    async with loopback.connect(serve_asgi) as conn:
        readers = []
        for sid in "ABCD":
            readers.append(await loopback.open(conn, sid))
            assert await asyncio.wait_for(conn.close_session(sid), 5) == loopback.agent.schema.CloseSessionResponse()
        assert (await conn.list_sessions()).sessions == []
        await asyncio.wait_for(asyncio.gather(*(loopback.ended[sid].wait() for sid in "ABCD")), 5)
        await asyncio.wait_for(asyncio.gather(*readers), 5)
        assert (
            loopback.active.total(),
            len(loopback.transport._stream_tasks),
            len(loopback.remote.session_streams),
        ) == (1, 1, 0)
        assert +loopback.active == {"connection": 1}
        assert not loopback.remote._draining


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "text"), [(1, "old"), (2, "old"), (2, "held")])
async def test_close_preserves_outstanding_reply(serve_asgi, version: int, text: str) -> None:
    loopback = _Loopback(version)
    async with loopback.connect(serve_asgi) as conn:
        reader = await loopback.open(conn, "A")
        await loopback.open(conn, "B")
        prompt = asyncio.create_task(loopback.prompt(conn, "A", text))
        await asyncio.wait_for(loopback.agent.entered.wait(), 5)
        await asyncio.wait_for(conn.close_session("A"), 5)
        await loopback.prompt(conn, "B")
        assert (await conn.list_sessions()).sessions == []
        assert not prompt.done() and not loopback.eof.is_set()
        loopback.agent.release.set()
        if version == 1:
            assert (await prompt).stop_reason == "cancelled"
        elif text == "old":
            assert loopback.client.inserted == ["old"]
            assert (await prompt).message_id == loopback.client.inserted[0]
        else:
            assert not loopback.client.inserted
            with pytest.raises(RequestError) as error:
                await prompt
            assert isinstance(error.value, RequestError) and error.value.code == -32800
        await asyncio.wait_for(asyncio.shield(reader), 5)
        await asyncio.wait_for(loopback.ended["A"].wait(), 5)
        assert +loopback.active == {"connection": 1, "B": 1}
        assert len(loopback.replies) == 7 and set(loopback.replies.values()) == {1}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [1, 2])
async def test_close_errors_and_repeat(serve_asgi, version: int) -> None:
    loopback = _Loopback(version)
    async with loopback.connect(serve_asgi) as conn:
        reader = await loopback.open(conn, "A")
        loopback.agent.close_error = -32602
        with pytest.raises(RequestError) as error:
            await conn.close_session("A")
        assert isinstance(error.value, RequestError) and error.value.code == -32602
        loopback.agent.release.set()
        await loopback.prompt(conn)
        assert not reader.done()
        loopback.agent.close_error = -32002
        with pytest.raises(RequestError) as error:
            await conn.close_session("A")
        assert isinstance(error.value, RequestError) and error.value.code == -32002
        await asyncio.wait_for(asyncio.shield(reader), 5)
        loopback.agent.close_error = 0
        assert await asyncio.wait_for(conn.close_session("A"), 5) == loopback.agent.schema.CloseSessionResponse()
        assert (await conn.list_sessions()).sessions == []


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [1, 2])
async def test_repeat_close_before_first_reply_arrives(serve_asgi, version: int) -> None:
    loopback = _Loopback(version)
    loopback.release_reply.clear()
    async with loopback.connect(serve_asgi) as conn:
        await loopback.open(conn, "A")
        first = asyncio.create_task(conn.close_session("A"))
        await asyncio.wait_for(loopback.reply.wait(), 5)
        loopback.agent.close_error = -32002
        second = asyncio.create_task(conn.close_session("A"))
        await asyncio.wait_for(loopback.agent.close_rejected.wait(), 5)
        loopback.release_reply.set()
        assert await asyncio.wait_for(first, 5) == loopback.agent.schema.CloseSessionResponse()
        with pytest.raises(RequestError) as error:
            await asyncio.wait_for(second, 5)
        assert isinstance(error.value, RequestError) and error.value.code == -32002
        assert not loopback.remote.session_streams


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("order", ["early", "late", "request", "response", "confirm", "ack", "both"])
async def test_reattach_same_session(serve_asgi, version: int, order: str) -> None:
    loopback = _Loopback(version)
    loopback.strip = order
    loopback.release_eof.clear()
    async with loopback.connect(serve_asgi) as conn:
        old = await loopback.open(conn, "A")
        await asyncio.wait_for(conn.close_session("A"), 5)
        if order in {"early", "late", "ack"}:
            await asyncio.wait_for(loopback.eof.wait(), 5)
        if order == "early":
            loopback.release_eof.set()
            await asyncio.wait_for(asyncio.shield(old), 5)
        attach = conn.load_session if version == 1 else conn.resume_session
        await asyncio.wait_for(attach(session_id="A", cwd="/"), 5)
        prompt = asyncio.create_task(loopback.prompt(conn))
        await asyncio.wait_for(loopback.agent.entered.wait(), 5)
        loopback.release_eof.set()
        if order in {"late", "ack"}:
            await asyncio.wait_for(asyncio.shield(old), 5)
        loopback.agent.release.set()
        result = await prompt
        if version == 1:
            assert result.stop_reason == "end_turn"
        else:
            assert result.message_id == "new"
        assert await loopback.prompt(conn) == result
        if order in {"request", "response", "confirm", "both"}:
            assert not old.done()
            assert loopback.statuses == [200, 200]
        else:
            assert loopback.statuses == [200, 200, 200]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [1, 2])
async def test_cancel_and_delete_do_not_retire_reader(serve_asgi, version: int) -> None:
    loopback = _Loopback(version)
    async with loopback.connect(serve_asgi) as conn:
        reader = await loopback.open(conn, "A")
        cancel = conn.cancel if version == 1 else conn.cancel_session
        await cancel("A")
        await asyncio.wait_for(loopback.agent.cancelled.wait(), 5)
        loopback.agent.release.set()
        await loopback.prompt(conn)
        assert await conn.delete_session("A") == loopback.agent.schema.DeleteSessionResponse()
        assert not reader.done()
        assert not loopback.eof.is_set()
        assert loopback.statuses == [200, 200]


@pytest.mark.asyncio
async def test_close_during_failed_resume(serve_asgi) -> None:
    loopback = _Loopback(2)
    loopback.agent.fail_resume = True
    async with loopback.connect(serve_asgi) as conn:
        reader = await loopback.open(conn, "A")
        attempt = asyncio.create_task(conn.resume_session(session_id="A", cwd="/"))
        await asyncio.wait_for(loopback.agent.entered.wait(), 5)
        await asyncio.wait_for(conn.close_session("A"), 5)
        loopback.agent.release.set()
        with pytest.raises(RequestError) as error:
            await asyncio.wait_for(attempt, 5)
        assert isinstance(error.value, RequestError) and error.value.code == -32800
        await asyncio.wait_for(asyncio.shield(reader), 5)
        assert not loopback.remote.session_streams


@pytest.mark.asyncio
async def test_close_reply_and_eof_before_post_ack(serve_asgi) -> None:
    loopback = _Loopback(1)
    async with loopback.connect(serve_asgi) as conn:
        reader = await loopback.open(conn, "A")
        loopback.ack.clear()
        close = asyncio.create_task(conn.close_session("A"))
        await asyncio.wait_for(asyncio.shield(reader), 5)
        loopback.ack.set()
        assert await asyncio.wait_for(close, 5) == schema.CloseSessionResponse()
        assert await asyncio.wait_for(conn.close_session("A"), 5) == schema.CloseSessionResponse()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session/load", "session/resume"])
async def test_close_reply_after_provisional_stream_fails(method: str) -> None:
    transport = _HttpTransport(0)
    for request_id, operation in enumerate((method, "session/close"), 1):
        await transport.deliver_to_agent(
            {"id": request_id, "method": operation, "params": {"sessionId": "A"}}, drain=True
        )
    replies = [
        {"id": 1, "error": RequestError.request_cancelled().to_error_obj()},
        {"id": 2, "error": RequestError.session_not_found("A").to_error_obj()},
    ]
    for reply in replies:
        await transport.send(reply)
    await transport.close()
    assert [message async for message in transport.connection_stream.iterate()] == replies


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_draining_reader_disconnect(shutdown: bool) -> None:
    transport = _HttpTransport(0)
    stream = OutboundStream(capacity=1)
    transport.session_streams["A"] = stream
    for request_id, operation in enumerate(("session/prompt", "session/close"), 1):
        await transport.deliver_to_agent(
            {"id": request_id, "method": operation, "params": {"sessionId": "A"}}, drain=True
        )
    close = {"id": 2, "result": {}}
    prompt = {"id": 1, "result": {"stopReason": "cancelled"}}
    with stream._reader_lease():
        await transport.send(close)
        if not shutdown:
            assert await anext(stream.iterate()) == close
        transport.release_stream("A", stream)
    pending = asyncio.create_task(transport.send(prompt))
    if shutdown:
        await transport.send({"id": 3, "result": {}})
        await transport.close()
    else:
        assert await asyncio.wait_for(anext(transport.connection_stream.iterate()), 2) == prompt
        await transport.close()
    await asyncio.wait_for(asyncio.shield(pending), 2)


@pytest.mark.asyncio
async def test_drain_full_queue_and_late_get() -> None:
    transport = _HttpTransport(0)
    stream = OutboundStream(capacity=1)
    transport.session_streams["A"] = stream
    for method, request_id in (("session/prompt", 1), ("session/close", "1")):
        await transport.deliver_to_agent(
            {"jsonrpc": "2.0", "method": method, "id": request_id, "params": {"sessionId": "A"}}, drain=True
        )
    update = {"method": "session/update", "params": {"sessionId": "A"}}
    close = {"id": "1", "result": {}}
    prompt = {"id": 1, "error": {"code": -32800, "message": "cancelled"}}
    await stream.push(update)
    started = asyncio.Event()

    async def push_update():
        started.set()
        await stream.push(update)

    sending = asyncio.create_task(push_update())
    await started.wait()
    closing = asyncio.create_task(transport.send(close))
    await transport.send({"id": 2, "result": {"sessions": []}})
    assert not closing.done() and not sending.done()
    assert transport.get_or_create_session_stream("A") is stream
    messages = stream.iterate()
    for expected in (update, update, close):
        assert await asyncio.wait_for(anext(messages), 5) == expected
    await asyncio.gather(sending, closing)
    await transport.send(prompt)
    assert await asyncio.wait_for(anext(messages), 5) == prompt
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(messages), 5)
    await transport.close()
    assert not transport.session_streams

"""Session stream lifetime across close, late replies and reattachment."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from typing import Any

import pytest
import pytest_asyncio

import acp
from acp import RequestError, schema
from acp.connection import StreamDirection, StreamEvent
from acp.experimental import AgentProtocolRouter, v2
from acp.http import create_http_stream
from acp.http.asgi import create_asgi_app
from acp.http.protocol import _DRAIN_HEADER, is_response_message
from acp.http.server import OutboundStream, _HttpTransport

pytestmark = pytest.mark.asyncio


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
    conn: Any
    transport: Any
    remote: _HttpTransport

    def __init__(self, version: int, strip: str) -> None:
        self.agent = _Agent(version)
        self.client: Any = _Client()
        router = AgentProtocolRouter(v1=lambda conn: self.agent, v2=lambda conn: self.agent)
        self.app = create_asgi_app(router)
        self.active: Counter[str] = Counter()
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.ended: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.eof = asyncio.Event()
        self.statuses: list[int] = []
        self.replies: Counter[Any] = Counter()
        self.strip = strip
        self.hold = ""
        self.paused = asyncio.Event()
        self.resume = asyncio.Event()

    async def pause(self, point: str) -> None:
        if self.hold == point:
            self.paused.set()
            await self.resume.wait()

    @staticmethod
    def _strip_header(event):
        event["headers"] = [(key, value) for key, value in event["headers"] if key != _DRAIN_HEADER.lower().encode()]

    def observe(self, event: StreamEvent) -> None:
        if event.direction == StreamDirection.INCOMING and is_response_message(event.message):
            self.replies[event.message["id"]] += 1

    async def _post(self, scope, receive, send) -> None:
        if self.strip == "request" or (self.strip == "confirm" and b"acp-session-id" in dict(scope["headers"])):
            self._strip_header(scope)

        async def confirm(event):
            if event["type"] == "http.response.start":
                if self.strip == "response":
                    self._strip_header(event)
                if event["status"] == 202:
                    await self.pause("ack")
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
                await self.pause("eof")
            elif sid == "A" and event.get("body", b"").startswith(b"data:"):
                await self.pause("reply")
            await send(event)

        try:
            await self.app(scope, receive, capture)
        finally:
            self.active.subtract([sid])
            self.ended[sid].set()

    async def open(self, sid: str = "A") -> asyncio.Task[None]:
        assert (await self.conn.new_session(cwd="/")).session_id == sid
        await asyncio.wait_for(self.started[sid].wait(), 5)
        return self.transport._session_streams[sid]

    async def prompt(self, sid="A", text="new"):
        return await asyncio.wait_for(self.conn.prompt(sid, [self.agent.schema.TextContentBlock(text=text)]), 5)

    async def close_session(self, sid="A"):
        return await asyncio.wait_for(self.conn.close_session(sid), 5)

    async def reattach(self) -> None:
        attach = self.conn.load_session if self.agent.schema is schema else self.conn.resume_session
        await asyncio.wait_for(attach(session_id="A", cwd="/"), 5)


@pytest.fixture(params=[1, 2])
def version(request) -> int:
    return request.param


@pytest.fixture
def strip() -> str:
    return ""


@pytest_asyncio.fixture
async def peer(serve_asgi, version, strip):
    loopback = _Loopback(version, strip)
    server = await serve_asgi(loopback)
    loopback.transport = create_http_stream(server.http_url)
    sdk: Any = acp if version == 1 else v2
    options = {} if version == 1 else {"info": v2.schema.Implementation(name="client", version="1")}
    async with sdk.connect_to_agent(loopback.client, loopback.transport, observers=[loopback.observe]) as conn:
        loopback.conn = conn
        await conn.initialize(version, **options)
        await asyncio.wait_for(loopback.started["connection"].wait(), 5)
        loopback.remote = loopback.agent.connection._conn._transport
        try:
            yield loopback
        finally:
            loopback.resume.set()
            loopback.agent.release.set()


async def _assert_error(request, code: int) -> None:
    with pytest.raises(RequestError) as error:
        await asyncio.wait_for(request, 5)
    assert isinstance(error.value, RequestError) and error.value.code == code


async def test_close_releases_session_streams(peer) -> None:
    readers = []
    for sid in "ABCD":
        readers.append(await peer.open(sid))
        assert await peer.close_session(sid) == peer.agent.schema.CloseSessionResponse()
        assert sid not in peer.remote.session_streams
    assert (await peer.conn.list_sessions()).sessions == []
    await asyncio.wait_for(asyncio.gather(*(peer.ended[sid].wait() for sid in "ABCD"), *readers), 5)
    assert +peer.active == {"connection": 1}
    assert len(peer.transport._stream_tasks) == 1
    assert not peer.remote.session_streams and not peer.remote._draining


@pytest.mark.parametrize(("version", "text"), [(1, "old"), (2, "old"), (2, "held")])
async def test_close_preserves_outstanding_reply(peer, version: int, text: str) -> None:
    reader = await peer.open()
    await peer.open("B")
    prompt = asyncio.create_task(peer.prompt(text=text))
    await asyncio.wait_for(peer.agent.entered.wait(), 5)
    await peer.close_session()
    await peer.prompt("B")
    assert (await peer.conn.list_sessions()).sessions == []
    assert not prompt.done() and not peer.eof.is_set()
    peer.agent.release.set()
    if version == 1:
        assert (await prompt).stop_reason == "cancelled"
    elif text == "old":
        assert peer.client.inserted == ["old"]
        assert (await prompt).message_id == peer.client.inserted[0]
    else:
        assert not peer.client.inserted
        await _assert_error(prompt, -32800)
    await asyncio.wait_for(asyncio.gather(reader, peer.ended["A"].wait()), 5)
    assert +peer.active == {"connection": 1, "B": 1}
    assert len(peer.replies) == 7 and set(peer.replies.values()) == {1}


async def test_close_errors_and_repeat(peer) -> None:
    reader = await peer.open()
    peer.agent.close_error = -32602
    await _assert_error(peer.conn.close_session("A"), -32602)
    peer.agent.release.set()
    await peer.prompt()
    assert not reader.done()
    peer.agent.close_error = -32002
    await _assert_error(peer.conn.close_session("A"), -32002)
    assert "A" not in peer.remote.session_streams
    await asyncio.wait_for(asyncio.shield(reader), 5)
    peer.agent.close_error = 0
    assert await peer.close_session() == peer.agent.schema.CloseSessionResponse()
    assert (await peer.conn.list_sessions()).sessions == []


async def test_repeat_close_before_first_reply_arrives(peer) -> None:
    await peer.open()
    peer.hold = "reply"
    first = asyncio.create_task(peer.close_session())
    await asyncio.wait_for(peer.paused.wait(), 5)
    peer.agent.close_error = -32002
    await _assert_error(peer.conn.close_session("A"), -32002)
    assert not first.done()
    peer.resume.set()
    assert await first == peer.agent.schema.CloseSessionResponse()
    assert not peer.remote.session_streams
    await peer.reattach()
    peer.agent.release.set()
    await peer.prompt()


@pytest.mark.parametrize(
    ("early", "strip"), [(True, ""), (False, ""), (False, "request"), (False, "response"), (False, "confirm")]
)
async def test_reattach_same_session(peer, version: int, early: bool, strip: str) -> None:
    old = await peer.open()
    peer.hold = "eof"
    await peer.close_session()
    if not strip:
        assert "A" not in peer.transport._session_streams
        await asyncio.wait_for(peer.eof.wait(), 5)
    if early:
        peer.resume.set()
        await asyncio.wait_for(asyncio.shield(old), 5)
    await peer.reattach()
    prompt = asyncio.create_task(peer.prompt())
    await asyncio.wait_for(peer.agent.entered.wait(), 5)
    peer.resume.set()
    if not strip:
        await asyncio.wait_for(asyncio.shield(old), 5)
    peer.agent.release.set()
    result = await prompt
    if version == 1:
        assert result.stop_reason == "end_turn"
    else:
        assert result.message_id == "new"
    assert await peer.prompt() == result
    assert old.done() == (not strip)
    assert peer.statuses == [200] * (2 if strip else 3)


async def test_cancel_and_delete_do_not_retire_reader(peer, version: int) -> None:
    reader = await peer.open()
    cancel = peer.conn.cancel if version == 1 else peer.conn.cancel_session
    await cancel("A")
    await asyncio.wait_for(peer.agent.cancelled.wait(), 5)
    peer.agent.release.set()
    await peer.prompt()
    assert await peer.conn.delete_session("A") == peer.agent.schema.DeleteSessionResponse()
    assert not reader.done() and not peer.eof.is_set()
    assert peer.statuses == [200, 200]


@pytest.mark.parametrize("version", [2])
async def test_close_during_failed_resume(peer) -> None:
    peer.agent.fail_resume = True
    reader = await peer.open()
    attempt = asyncio.create_task(peer.conn.resume_session(session_id="A", cwd="/"))
    await asyncio.wait_for(peer.agent.entered.wait(), 5)
    await peer.close_session()
    assert not peer.remote.session_streams
    peer.agent.release.set()
    await _assert_error(attempt, -32800)
    await asyncio.wait_for(asyncio.shield(reader), 5)
    assert not peer.remote.session_streams


@pytest.mark.parametrize("version", [1])
async def test_close_reply_and_eof_before_post_ack(peer) -> None:
    reader = await peer.open()
    peer.hold = "ack"
    close = asyncio.create_task(peer.close_session())
    await asyncio.wait_for(asyncio.shield(reader), 5)
    peer.resume.set()
    assert await close == schema.CloseSessionResponse()
    assert await peer.close_session() == schema.CloseSessionResponse()


async def _register_close(transport: _HttpTransport, method: str, close_id: int | str = 2) -> None:
    for request_id, operation in ((1, method), (close_id, "session/close")):
        await transport.deliver_to_agent(
            {"id": request_id, "method": operation, "params": {"sessionId": "A"}}, drain=True
        )


@pytest.mark.parametrize("method", ["session/load", "session/resume"])
@pytest.mark.parametrize("close_first", [False, True])
async def test_close_with_failed_attachment(method: str, close_first: bool) -> None:
    transport = _HttpTransport(0, supports_drain=True)
    await _register_close(transport, method)
    failed = {"id": 1, "error": RequestError.request_cancelled().to_error_obj()}
    close = {"id": 2, "error": RequestError.session_not_found("A").to_error_obj()}
    for reply in (close, failed) if close_first else (failed, close):
        await transport.send(reply)
    if close_first:
        stream = transport.get_or_create_session_stream("A")
        assert await asyncio.wait_for(anext(stream.iterate()), 2) == close
    await transport.close()
    replies = [message async for message in transport.connection_stream.iterate()]
    assert replies == ([failed] if close_first else [failed, close])


@pytest.mark.parametrize("shutdown", [False, True])
async def test_draining_reader_disconnect(shutdown: bool) -> None:
    transport = _HttpTransport(0, supports_drain=True)
    stream = OutboundStream(capacity=1)
    transport.session_streams["A"] = stream
    await _register_close(transport, "session/prompt")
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
    else:
        assert await asyncio.wait_for(anext(transport.connection_stream.iterate()), 2) == prompt
    await transport.close()
    await asyncio.wait_for(asyncio.shield(pending), 2)


async def test_drain_full_queue_and_late_get() -> None:
    transport = _HttpTransport(0, supports_drain=True)
    stream = OutboundStream(capacity=1)
    transport.session_streams["A"] = stream
    await _register_close(transport, "session/prompt", close_id="1")
    update = {"method": "session/update", "params": {"sessionId": "A"}}
    close = {"id": "1", "result": {}}
    prompt = {"id": 1, "error": {"code": -32800, "message": "cancelled"}}
    await stream.push(update)
    started = asyncio.Event()

    async def submit(operation):
        started.set()
        await operation

    sending = asyncio.create_task(submit(stream.push(update)))
    await started.wait()
    started.clear()
    closing = asyncio.create_task(submit(transport.send(close)))
    await started.wait()
    assert not closing.done() and not sending.done()
    assert transport.get_or_create_session_stream("A") is stream
    messages = stream.iterate()
    assert await anext(messages) == update
    await transport.send({"id": 2, "result": {"sessions": []}})
    for expected in (update, close):
        assert await asyncio.wait_for(anext(messages), 5) == expected
    await asyncio.gather(sending, closing)
    await transport.send(prompt)
    assert await asyncio.wait_for(anext(messages), 5) == prompt
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(messages), 5)
    await transport.close()
    assert not transport.session_streams

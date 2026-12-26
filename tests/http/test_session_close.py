"""Session stream lifetime across close, late replies and reattachment."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from typing import Any

import pytest
import pytest_asyncio
from starlette.datastructures import MutableHeaders

import acp
from acp import RequestError, schema
from acp.connection import StreamDirection, StreamEvent
from acp.experimental import AgentProtocolRouter, v2
from acp.http import create_http_stream
from acp.http.asgi import create_asgi_app
from acp.http.protocol import _DRAIN_HEADER, SESSION_ID_HEADER, is_response_message
from acp.http.server import OutboundStream, _HttpTransport
from tests.http.test_v2_loopback import CapturingClient

pytestmark = pytest.mark.asyncio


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

    async def cancel_session(self, **kwargs: Any) -> None:
        self.cancelled.set()

    async def delete_session(self, **kwargs: Any) -> v2.schema.DeleteSessionResponse:
        return v2.schema.DeleteSessionResponse()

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

    def __init__(self, version: int, strip: str) -> None:
        self.agent = _Agent(version)
        self.client: Any = CapturingClient()
        router = AgentProtocolRouter(v1=lambda conn: self.agent, v2=lambda conn: self.agent)
        self.app = create_asgi_app(router)
        self.active: Counter[str] = Counter()
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.ended: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.statuses: list[int] = []
        self.replies: Counter[Any] = Counter()
        self.strip = strip
        self.hold = ""
        self.eof = asyncio.Event()
        self.paused = asyncio.Event()
        self.resume = asyncio.Event()

    async def pause(self, point: str) -> None:
        if self.hold == point:
            self.paused.set()
            await self.resume.wait()

    def observe(self, event: StreamEvent) -> None:
        if event.direction == StreamDirection.INCOMING and is_response_message(event.message):
            self.replies[event.message["id"]] += 1

    async def _observe_get(self, sid: str, event: dict[str, Any]) -> None:
        if event["type"] == "http.response.start":
            self.statuses.append(event["status"])
            self.started[sid].set()
        elif sid == "A" and not event.get("more_body"):
            self.eof.set()
            await self.pause("eof")
        elif sid == "A" and event.get("body", b"").startswith(b"data:"):
            await self.pause("reply")

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("method") not in ("GET", "POST"):
            return await self.app(scope, receive, send)
        headers = MutableHeaders(scope=scope)
        sid = headers.get(SESSION_ID_HEADER, "connection")
        stage = "confirm" if SESSION_ID_HEADER in headers else "request"
        is_get = scope["method"] == "GET"
        if is_get:
            self.active[sid] += 1
        elif self.strip == stage:
            del headers[_DRAIN_HEADER]

        async def capture(event):
            if is_get:
                await self._observe_get(sid, event)
            elif event.get("status") == 200 and self.strip == "response":
                del MutableHeaders(scope=event)[_DRAIN_HEADER]
            elif event.get("status") == 202:
                await self.pause("ack")
            await send(event)

        try:
            await self.app(scope, receive, capture)
        finally:
            if is_get:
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
        try:
            yield loopback
        finally:
            loopback.resume.set()
            loopback.agent.release.set()


async def _assert_error(request, code: int) -> None:
    with pytest.raises(RequestError, check=lambda error: error.code == code):
        await asyncio.wait_for(request, 5)


@pytest.mark.parametrize("version", [1, 2])
async def test_close_releases_session_streams(peer) -> None:
    remote = peer.agent.connection._conn._transport
    readers = []
    for sid in "ABCD":
        readers.append(await peer.open(sid))
        assert await peer.close_session(sid) == peer.agent.schema.CloseSessionResponse()
        assert sid not in remote.session_streams
    assert (await peer.conn.list_sessions()).sessions == []
    await asyncio.wait_for(asyncio.gather(*(peer.ended[sid].wait() for sid in "ABCD"), *readers), 5)
    assert +peer.active == {"connection": 1}
    assert len(peer.transport._stream_tasks) == 1
    assert not remote.session_streams and not remote._draining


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
        inserted = [msg.message_id for _, msg in peer.client.updates if isinstance(msg, v2.schema.UserMessageUpdate)]
        assert inserted == ["old"]
        assert (await prompt).message_id == inserted[0]
    else:
        assert not peer.client.updates
        await _assert_error(prompt, -32800)
    await asyncio.wait_for(asyncio.gather(reader, peer.ended["A"].wait()), 5)
    assert +peer.active == {"connection": 1, "B": 1}
    assert len(peer.replies) == 7 and set(peer.replies.values()) == {1}


@pytest.mark.parametrize("version", [1])
async def test_close_errors_and_repeat(peer) -> None:
    reader = await peer.open()
    peer.agent.close_error = -32602
    await _assert_error(peer.conn.close_session("A"), -32602)
    peer.agent.release.set()
    await peer.prompt()
    assert not reader.done()
    peer.agent.close_error = -32002
    await _assert_error(peer.conn.close_session("A"), -32002)
    assert "A" not in peer.transport._session_streams
    await asyncio.wait_for(asyncio.shield(reader), 5)
    peer.agent.close_error = 0
    assert await peer.close_session() == peer.agent.schema.CloseSessionResponse()
    assert (await peer.conn.list_sessions()).sessions == []


@pytest.mark.parametrize("version", [2])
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
    await asyncio.wait_for(peer.conn.resume_session(session_id="A", cwd="/"), 5)
    peer.agent.release.set()
    await peer.prompt()


@pytest.mark.parametrize("version", [1, 2])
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
    attach = peer.conn.load_session if version == 1 else peer.conn.resume_session
    await asyncio.wait_for(attach(session_id="A", cwd="/"), 5)
    prompt = asyncio.create_task(peer.prompt())
    await asyncio.wait_for(peer.agent.entered.wait(), 5)
    peer.resume.set()
    if not early and not strip:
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


@pytest.mark.parametrize("version", [2])
async def test_cancel_and_delete_do_not_retire_reader(peer) -> None:
    reader = await peer.open()
    await peer.conn.cancel_session("A")
    await asyncio.wait_for(peer.agent.cancelled.wait(), 5)
    peer.agent.release.set()
    await peer.prompt()
    assert await peer.conn.delete_session("A") == v2.schema.DeleteSessionResponse()
    assert not reader.done() and not peer.eof.is_set()
    assert peer.statuses == [200, 200]


@pytest.mark.parametrize("version", [2])
async def test_close_during_failed_resume(peer) -> None:
    peer.agent.fail_resume = True
    reader = await peer.open()
    attempt = asyncio.create_task(peer.conn.resume_session(session_id="A", cwd="/"))
    await asyncio.wait_for(peer.agent.entered.wait(), 5)
    await peer.close_session()
    assert "A" not in peer.transport._session_streams
    peer.agent.release.set()
    await _assert_error(attempt, -32800)
    await asyncio.wait_for(asyncio.shield(reader), 5)


@pytest.mark.parametrize("version", [1])
async def test_close_reply_and_eof_before_post_ack(peer) -> None:
    reader = await peer.open()
    peer.hold = "ack"
    close = asyncio.create_task(peer.close_session())
    await asyncio.wait_for(asyncio.shield(reader), 5)
    peer.resume.set()
    assert await close == schema.CloseSessionResponse()
    assert await peer.close_session() == schema.CloseSessionResponse()


async def _pending_close(method: str, stream: OutboundStream | None = None) -> _HttpTransport:
    transport = _HttpTransport(0, supports_drain=True)
    if stream is not None:
        transport.session_streams["A"] = stream
    for request_id, operation in ((1, method), ("1", "session/close")):
        request = {"id": request_id, "method": operation, "params": {"sessionId": "A"}}
        await transport.deliver_to_agent(request, drain=True)
    return transport


@pytest.mark.parametrize(("method", "close_first"), [("session/load", True), ("session/resume", False)])
async def test_close_with_failed_attachment(method: str, close_first: bool) -> None:
    transport = await _pending_close(method)
    failed = {"id": 1, "error": RequestError.request_cancelled().to_error_obj()}
    close = {"id": "1", "error": RequestError.session_not_found("A").to_error_obj()}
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
    stream = OutboundStream(capacity=1)
    transport = await _pending_close("session/prompt", stream)
    close = {"id": "1", "result": {}}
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
    stream = OutboundStream(capacity=1)
    transport = await _pending_close("session/prompt", stream)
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

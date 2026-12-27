"""Exercise prompt streams on a real JSON-RPC connection."""

import asyncio
import json

import pytest

from acp import PromptRequest, PromptResponse, SessionNotification, connect_to_agent
from acp.exceptions import RequestError
from acp.schema import AgentMessageChunk, TextContentBlock


def prompt(session_id="one"):
    return PromptRequest(session_id=session_id, prompt=[TextContentBlock(text="question")])


def chunk(event):
    assert isinstance(event, SessionNotification)
    assert isinstance(event.update, AgentMessageChunk)
    assert isinstance(event.update.content, TextContentBlock)
    return event.session_id, event.update.content.text


def update(session_id, text):
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id,
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}},
        },
    }


def response(request, reason="end_turn"):
    return {"jsonrpc": "2.0", "id": request["id"], "result": {"stopReason": reason}}


async def read(server):
    return json.loads(await asyncio.wait_for(server.server_reader.readline(), timeout=2))


async def send(server, *messages):
    for message in messages:
        server.server_writer.write((json.dumps(message) + "\n").encode())
    await server.server_writer.drain()


@pytest.mark.asyncio
async def test_two_live_streams_keep_updates_and_responses_in_their_own_session(server, client):
    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt()) as one,
        conn.prompt_stream(prompt("two")) as two,
    ):
        first, second = await read(server), await read(server)
        assert first["method"] == second["method"] == "session/prompt"
        await send(server, update("two", "a"), update("one", "b"))
        part = await asyncio.wait_for(anext(one), timeout=2)
        assert isinstance(part, SessionNotification)
        assert part.session_id == "one"
        assert chunk(part) == ("one", "b")
        await send(server, update("two", "c"), response(second), response(first))
        rest = [event async for event in one]
        assert len(rest) == 1 and isinstance(rest[0], PromptResponse)
        events = [event async for event in two]
        assert [chunk(event) for event in events[:-1]] == [("two", "a"), ("two", "c")]
        assert isinstance(events[-1], PromptResponse)
        assert events[-1].stop_reason == "end_turn"
        assert len(client.notifications) == 3


@pytest.mark.asyncio
async def test_updates_before_error_and_same_session_exclusion(server, client):
    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt()) as events,
    ):
        pending = await read(server)
        with pytest.raises(RuntimeError, match="already active"):
            async with conn.prompt_stream(prompt()):
                pytest.fail("a second reader took over the same session")
        with pytest.raises(RuntimeError, match="owns this session"):
            await conn.prompt(session_id="one", prompt=prompt().prompt)
        error = {"jsonrpc": "2.0", "id": pending["id"], "error": {"code": -32603, "message": "failed"}}
        await send(server, update("one", "partial"), error)
        assert chunk(await anext(events)) == ("one", "partial")
        with pytest.raises(RequestError, match="failed"):
            await anext(events)


@pytest.mark.asyncio
async def test_plain_prompt_owns_its_session_too(server, client):
    async with connect_to_agent(client, server.client_writer, server.client_reader) as conn:
        task = asyncio.create_task(conn.prompt(session_id="one", prompt=prompt().prompt))
        pending = await read(server)
        with pytest.raises(RuntimeError, match="already active"):
            async with conn.prompt_stream(prompt()):
                pytest.fail("a stream attached to a plain prompt")
        await send(server, response(pending))
        assert (await task).stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_explicit_cancel_drains_the_agent_response(server, client):
    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt()) as events,
    ):
        # No pre-read: an immediate cancel must follow the prompt on the wire.
        await conn.cancel(session_id="one")
        pending = await read(server)
        assert pending["method"] == "session/prompt"
        cancel = await read(server)
        assert cancel["method"] == "session/cancel"
        await send(server, update("one", "last"), response(pending, "cancelled"))
        assert chunk(await anext(events)) == ("one", "last")
        final = await anext(events)
        assert isinstance(final, PromptResponse)
        assert final.stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_early_exit_cancels_rpc_and_releases_session(server, client):
    async with connect_to_agent(client, server.client_writer, server.client_reader) as conn:
        async with conn.prompt_stream(prompt()) as events:
            pending = await read(server)
            await send(server, update("one", "first"))
            assert chunk(await anext(events)) == ("one", "first")
        cancel = await read(server)
        assert cancel["method"] == "$/cancel_request"
        assert cancel["params"]["requestId"] == pending["id"]
        await send(server, response(pending, "cancelled"))
        async with conn.prompt_stream(prompt()) as again:
            await send(server, response(await read(server)))
            assert isinstance(await anext(again), PromptResponse)


@pytest.mark.asyncio
async def test_slow_reader_detects_overflow_without_stalling_other_sessions(server, client):
    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt(), max_pending=1) as events,
    ):
        first = await read(server)
        async with conn.prompt_stream(prompt("two")) as other:
            second = await read(server)
            await send(server, update("one", "a"), update("one", "b"), response(first), response(second))
            assert isinstance(await asyncio.wait_for(anext(other), timeout=2), PromptResponse)
        assert chunk(await anext(events)) == ("one", "a")
        with pytest.raises(BufferError):
            await anext(events)


@pytest.mark.asyncio
async def test_stream_without_update_callback(server, client):
    client.session_update = None

    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt()) as events,
    ):
        pending = await read(server)
        await send(server, update("one", "hello"), response(pending))
        assert chunk(await anext(events)) == ("one", "hello")
        assert isinstance(await anext(events), PromptResponse)
        with pytest.raises(StopAsyncIteration):
            await anext(events)


@pytest.mark.asyncio
async def test_disconnect_wakes_consumer(server, client):
    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt()) as events,
    ):
        await read(server)
        server.server_writer.close()
        with pytest.raises((ConnectionError, RuntimeError, RequestError)):
            await asyncio.wait_for(anext(events), timeout=2)


@pytest.mark.asyncio
async def test_callback_and_stream_do_not_share_mutable_updates(server, client):
    started, release = asyncio.Event(), asyncio.Event()

    async def session_update(session_id, update, **kwargs):
        update.content.text = "changed in callback"
        started.set()
        await release.wait()

    client.session_update = session_update
    async with (
        connect_to_agent(client, server.client_writer, server.client_reader) as conn,
        conn.prompt_stream(prompt()) as events,
    ):
        pending = await read(server)
        await send(server, update("one", "original"), response(pending))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            assert chunk(await asyncio.wait_for(anext(events), timeout=2)) == ("one", "original")
        finally:
            release.set()
        assert isinstance(await asyncio.wait_for(anext(events), timeout=2), PromptResponse)


@pytest.mark.asyncio
async def test_failed_send_does_not_block_entering_the_stream(server, client):
    async with connect_to_agent(client, server.client_writer, server.client_reader) as conn:
        await conn.close()

        async def consume():
            async with conn.prompt_stream(prompt()) as events:
                await anext(events)

        for _ in range(2):
            with pytest.raises(ConnectionError, match="closed"):
                await asyncio.wait_for(consume(), timeout=2)

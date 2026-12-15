from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest

from acp._transport import memory_transport_pair
from acp.agent.connection import AgentSideConnection
from acp.client.connection import ClientSideConnection
from acp.connection import Connection
from acp.exceptions import RequestError
from acp.experimental import v2

LARGE_PARAMS = "x" * (70 * 1024)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "connect", [AgentSideConnection, ClientSideConnection, v2.AgentSideConnection, v2.ClientSideConnection]
)
async def test_on_connect_failure_does_not_start_receiving(connect: Callable[..., Any]) -> None:
    received = asyncio.Event()

    class Transport:
        async def receive(self) -> None:
            received.set()
            await asyncio.Event().wait()

        async def send(self, message: dict[str, Any]) -> None:
            pytest.fail(f"Unexpected message: {message}")

        async def close(self) -> None:
            pass

    class FailingHooks:
        def on_connect(self, connection: Any) -> None:
            self.connection = connection
            raise RuntimeError("on_connect failed")

    hooks = FailingHooks()
    try:
        with pytest.raises(RuntimeError, match="on_connect failed"):
            connect(hooks, Transport())
        await asyncio.sleep(0)
        assert not received.is_set()
    finally:
        await hooks.connection.close()


async def _summarize(method: str, params: Any, is_notification: bool) -> Any:
    return {"length": len(params["data"]), "last": params["data"][-1]}


@pytest.mark.asyncio
async def test_consecutive_large_frames_reach_handler(server) -> None:
    payloads = [{"data": LARGE_PARAMS}, {"data": LARGE_PARAMS + "2"}, {"data": "next"}]
    frames = [
        {"jsonrpc": "2.0", "id": index, "method": "echo", "params": params} for index, params in enumerate(payloads)
    ]
    async with Connection(_summarize, server.client_writer, server.client_reader):
        server.server_writer.writelines((json.dumps(frame) + "\n").encode() for frame in frames)
        await server.server_writer.drain()
        replies = [json.loads(await asyncio.wait_for(server.server_reader.readline(), timeout=1)) for _ in frames]

    assert {reply["id"]: reply["result"] for reply in replies} == {
        index: {"length": len(params["data"]), "last": params["data"][-1]} for index, params in enumerate(payloads)
    }


@pytest.mark.asyncio
async def test_eof_during_large_frame_rejects_pending_request(server) -> None:
    async with Connection(_summarize, server.client_writer, server.client_reader) as conn:
        request = asyncio.create_task(conn.send_request("probe"))
        await asyncio.wait_for(server.server_reader.readline(), timeout=1)
        server.server_writer.write(('{"jsonrpc":"2.0","result":"' + LARGE_PARAMS).encode())
        server.server_writer.write_eof()

        with pytest.raises(ConnectionError, match="Connection closed"):
            await asyncio.wait_for(request, timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("partial_frame", [False, True])
async def test_receive_timeout_is_reported_by_main_loop(server, partial_frame: bool) -> None:
    async with Connection(
        _summarize, server.client_writer, server.client_reader, listening=False, receive_timeout=0.1
    ) as conn:
        if partial_frame:
            server.server_writer.write(('{"jsonrpc":"2.0","result":"' + LARGE_PARAMS).encode())
            await server.server_writer.drain()

        with pytest.raises(RequestError, check=lambda error: error.data == {"details": "Agent timeout"}):
            await asyncio.wait_for(conn.main_loop(), timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("start_background", [False, True], ids=["manual", "manual-then-background"])
@pytest.mark.parametrize("local_close", [False, True], ids=["peer-eof", "local-close"])
async def test_manual_listeners_share_one_receive_loop(start_background: bool, local_close: bool) -> None:
    local, peer = memory_transport_pair()
    async with Connection(_summarize, local, listening=False) as conn:
        listeners = [asyncio.create_task(conn.main_loop())]
        try:
            # Complete a real exchange before joining the manually started listener.
            await peer.send({"jsonrpc": "2.0", "id": 1, "method": "echo", "params": {"data": "hi"}})
            reply = await asyncio.wait_for(peer.receive(), timeout=1)
            assert reply is not None and reply["result"] == {"length": 2, "last": "i"}

            if start_background:
                conn.start_listening()
            listeners.append(asyncio.create_task(conn.main_loop()))
            if local_close:
                await conn.close()  # The peer is still open and won't send EOF.
            else:
                await peer.close()  # Exactly one EOF is available to the readers.

            _, pending = await asyncio.wait(listeners, timeout=1)
            assert not pending
            assert [listener.result() for listener in listeners] == [None, None]
        finally:
            await peer.close()
            for listener in listeners:
                listener.cancel()
            await asyncio.gather(*listeners, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("listening", [False, True], ids=["manual", "background"])
async def test_canceling_one_listener_keeps_receiving(listening: bool) -> None:
    local, peer = memory_transport_pair()
    async with Connection(_summarize, local, listening=listening) as conn:
        listener = asyncio.create_task(conn.main_loop())
        other = asyncio.create_task(conn.main_loop())
        request = asyncio.create_task(conn.send_request("probe"))
        try:
            frame = await asyncio.wait_for(peer.receive(), timeout=1)
            assert frame is not None
            listener.cancel()
            assert await listener is None

            await peer.send({"jsonrpc": "2.0", "id": frame["id"], "result": "ok"})
            assert await asyncio.wait_for(request, timeout=1) == "ok"
            assert not other.done()
            await peer.close()
            await asyncio.wait_for(other, timeout=1)
        finally:
            await peer.close()
            for task in (listener, other, request):
                task.cancel()
            await asyncio.gather(listener, other, request, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("listening", [False, True], ids=["manual", "background"])
async def test_closed_connection_does_not_start_listening(listening: bool) -> None:
    local, peer = memory_transport_pair()
    conn = Connection(_summarize, local, listening=listening)
    # Close immediately, before a background receiver has had a chance to run.
    await conn.close()
    try:
        conn.start_listening()
        await asyncio.wait_for(conn.main_loop(), timeout=1)
    finally:
        await peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["close", "start"])
async def test_eager_listener_owns_receiver_before_dispatching_buffered_messages(action: str) -> None:
    eager_factory = getattr(asyncio, "eager_task_factory", None)
    if eager_factory is None:
        pytest.skip("asyncio.eager_task_factory requires Python 3.12+")

    local, peer = memory_transport_pair()
    handled = asyncio.Event()

    async def handler(method: str, params: Any, is_notification: bool) -> None:
        if action == "close":
            await conn.close()
        else:
            conn.start_listening()
        handled.set()

    async with Connection(handler, local, listening=False) as conn:
        await peer.send({"jsonrpc": "2.0", "method": "ready"})
        loop = asyncio.get_running_loop()
        previous_factory = loop.get_task_factory()
        loop.set_task_factory(eager_factory)
        try:
            listener = asyncio.create_task(conn.main_loop())
            await asyncio.wait_for(handled.wait(), timeout=1)
            if action == "start":
                await peer.close()
            _, pending = await asyncio.wait({listener}, timeout=1)
            assert not pending
            assert listener.result() is None
        finally:
            loop.set_task_factory(previous_factory)
            await peer.close()
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.asyncio
async def test_memory_transport_snapshots_each_notification_at_send() -> None:
    local, peer = memory_transport_pair()
    chunk = {"type": "text", "text": "first"}
    params: dict[str, Any] = {"sessionId": "s", "update": {"sessionUpdate": "agent_message_chunk", "content": chunk}}
    async with Connection(_summarize, local, listening=False) as conn:
        await conn.send_notification("session/update", params)
        chunk["text"] = "second"
        await conn.send_notification("session/update", params)

        first = await peer.receive()
        second = await peer.receive()
        assert first is not None and second is not None
        assert first["params"]["update"]["content"]["text"] == "first"
        assert second["params"]["update"]["content"]["text"] == "second"
    await peer.close()

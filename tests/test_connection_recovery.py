from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest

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

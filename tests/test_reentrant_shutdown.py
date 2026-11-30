"""Closing a connection from its own task must not cancel/gather that task."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from acp._transport import memory_transport_pair
from acp.connection import Connection


@pytest.mark.parametrize("caller", ["notification", "request", "observer"])
@pytest.mark.parametrize("siblings", [False, True])
def test_shutdown_from_owned_task(caller: str, siblings: bool) -> None:
    # A regression can poison cancellation cleanup with a self-await cycle.
    # Run the real asyncio loop in a bounded child, not pytest's own loop.
    source = r"""
import asyncio
from acp.connection import Connection
from acp._transport import memory_transport_pair

async def main():
    finished = asyncio.Event()
    sibling_started = asyncio.Event()
    sibling_stopped = asyncio.Event()
    async def sibling():
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            sibling_stopped.set()
    local, peer = memory_transport_pair()
    async def handler(method, params, is_notification):
        if method == 'sibling':
            await sibling()
        elif CALLER != 'observer':
            await close_here()
    async def observer(event):
        if event.message.get('method') == 'stop':
            await close_here()
    connection = Connection(handler, local, observers=[observer] if CALLER == 'observer' else [])
    async def close_here():
        await connection.close()
        await asyncio.sleep(0)
        assert not asyncio.current_task().cancelled()
        if SIBLINGS:
            assert sibling_stopped.is_set()
        finished.set()
    if SIBLINGS:
        await peer.send({'jsonrpc': '2.0', 'method': 'sibling', 'id': 2})
        await asyncio.wait_for(sibling_started.wait(), 2)
    message = {'jsonrpc': '2.0', 'method': 'stop'}
    if CALLER == 'request':
        message['id'] = 1
    await peer.send(message)
    await asyncio.wait_for(finished.wait(), 2)
    await asyncio.sleep(0)
    await connection.close()
    await peer.close()
    print('closed cleanly')
asyncio.run(main())
"""
    source = source.replace("CALLER", repr(caller)).replace("SIBLINGS", repr(siblings))
    result = subprocess.run(  # noqa: S603 - bounded, fixed-source asyncio regression probe
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=8,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "closed cleanly" in result.stdout
    assert "RecursionError" not in result.stderr
    assert "Task was destroyed" not in result.stderr


@pytest.mark.asyncio
async def test_external_shutdown_awaits_in_flight_handler_cleanup() -> None:
    started: asyncio.Queue[str] = asyncio.Queue()
    stopped: set[str] = set()

    async def handler(method: str, params: Any, is_notification: bool) -> None:
        started.put_nowait(method)
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            stopped.add(method)

    local, peer = memory_transport_pair()
    async with Connection(handler, local) as conn:
        try:
            for identifier, method in enumerate(("first", "second")):
                await peer.send({"jsonrpc": "2.0", "id": identifier, "method": method})
                assert await asyncio.wait_for(started.get(), timeout=1) == method

            await asyncio.wait_for(conn.close(), timeout=1)
            assert stopped == {"first", "second"}
        finally:
            await peer.close()

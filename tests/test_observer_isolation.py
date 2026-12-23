"""Stream observers receive isolated copies of each JSON-RPC message."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from acp._transport import memory_transport_pair
from acp.connection import Connection, StreamDirection, StreamEvent


@pytest.mark.asyncio
async def test_outgoing_observers_receive_isolated_message_copies() -> None:
    local, peer = memory_transport_pair()
    seen: list[StreamEvent] = []

    def redact(event: StreamEvent) -> None:
        event.message["params"]["nested"]["items"].clear()
        event.message["params"]["label"] = "<redacted>"

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        return None

    payload = {"label": "original", "nested": {"items": ["a", "b"]}}
    async with Connection(handler, local, observers=[redact, seen.append], listening=False) as conn:
        await conn.send_notification("example", payload)
        wire = await asyncio.wait_for(peer.receive(), timeout=1)

    await peer.close()
    assert wire is not None
    assert wire["params"] == {"label": "original", "nested": {"items": ["a", "b"]}}
    assert payload == {"label": "original", "nested": {"items": ["a", "b"]}}
    assert len(seen) == 1
    assert seen[0].direction is StreamDirection.OUTGOING
    assert seen[0].message["params"] == {"label": "original", "nested": {"items": ["a", "b"]}}


@pytest.mark.asyncio
async def test_incoming_observers_receive_isolated_message_copies() -> None:
    local, peer = memory_transport_pair()
    handled: list[Any] = []
    seen: list[StreamEvent] = []
    done = asyncio.Event()

    def redact(event: StreamEvent) -> None:
        if event.direction is StreamDirection.INCOMING:
            event.message["params"]["nested"]["items"].clear()
            event.message["params"]["label"] = "<redacted>"

    async def async_record(event: StreamEvent) -> None:
        if event.direction is StreamDirection.INCOMING:
            seen.append(event)
            done.set()

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        handled.append(params)
        return "ok"

    async with Connection(handler, local, observers=[redact, async_record]):
        await peer.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "example",
            "params": {"label": "original", "nested": {"items": ["a", "b"]}},
        })
        reply = await asyncio.wait_for(peer.receive(), timeout=1)
        await asyncio.wait_for(done.wait(), timeout=1)

    await peer.close()
    assert reply is not None and reply["result"] == "ok"
    assert handled == [{"label": "original", "nested": {"items": ["a", "b"]}}]
    assert len(seen) == 1
    assert seen[0].message["params"] == {"label": "original", "nested": {"items": ["a", "b"]}}

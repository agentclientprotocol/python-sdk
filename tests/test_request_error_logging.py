"""Unhandled RPC handler exceptions remain visible to application logging."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from acp._transport import memory_transport_pair
from acp.connection import Connection, StreamDirection, StreamEvent
from acp.exceptions import RequestError


@pytest.mark.asyncio
@pytest.mark.parametrize("notification", [False, True], ids=["request", "notification"])
async def test_unhandled_handler_exception_is_logged(caplog: pytest.LogCaptureFixture, notification: bool) -> None:
    client, server = memory_transport_pair()

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "explode":
            raise RuntimeError("kaboom")
        return "pong"

    replies = []

    def record(event: StreamEvent) -> None:
        if event.direction == StreamDirection.OUTGOING:
            replies.append(event.message)

    async with Connection(handler, client) as peer, Connection(handler, server, observers=[record]):
        with caplog.at_level(logging.ERROR):
            if notification:
                await peer.send_notification("explode")
            else:
                with pytest.raises(RequestError) as exc:
                    await asyncio.wait_for(peer.send_request("explode"), timeout=1)
                assert isinstance(exc.value, RequestError)
                assert exc.value.code == -32603
                assert str(exc.value) == "Internal error"
                assert exc.value.data == {"details": "kaboom"}
            assert await asyncio.wait_for(peer.send_request("ping"), timeout=1) == "pong"

    assert len(replies) == (1 if notification else 2)
    records = [record for record in caplog.records if record.levelno == logging.ERROR and record.exc_info]
    assert len(records) == 1
    assert "method=explode" in records[0].getMessage()
    assert records[0].exc_info is not None
    error = records[0].exc_info[1]
    assert isinstance(error, RuntimeError)
    assert str(error) == "kaboom"

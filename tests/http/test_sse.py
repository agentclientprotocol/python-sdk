from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from acp._sse import parse_sse_stream


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


async def _collect(*parts: bytes) -> list[dict]:
    return [event async for event in parse_sse_stream(_chunks(*parts))]


@pytest.mark.asyncio
async def test_parse_sse_stream_flushes_trailing_event_without_blank_line() -> None:
    assert await _collect(b'data: {"jsonrpc":"2.0","method":"a"}\n') == [{"jsonrpc": "2.0", "method": "a"}]


@pytest.mark.asyncio
async def test_parse_sse_stream_keeps_final_line_without_newline() -> None:
    events = await _collect(
        b'data: {"jsonrpc":"2.0","method":"a"}\n\n',
        b'data: {"jsonrpc":"2.0",',
        b'"method":"b"}',
    )
    assert events == [{"jsonrpc": "2.0", "method": "a"}, {"jsonrpc": "2.0", "method": "b"}]


@pytest.mark.asyncio
async def test_parse_sse_stream_ignores_trailing_comment_without_newline() -> None:
    assert await _collect(b'data: {"jsonrpc":"2.0","method":"a"}\n\n', b": keepalive") == [
        {"jsonrpc": "2.0", "method": "a"}
    ]

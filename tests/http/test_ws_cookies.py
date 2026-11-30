"""WebSocket clients carry cookies from one handshake to the next."""

from __future__ import annotations

import asyncio
from http.cookies import SimpleCookie
from typing import Any

import pytest
from websockets.asyncio.server import serve

from acp._cookies import MemoryAcpCookieStore
from acp.ws.client import create_websocket_stream


@pytest.mark.asyncio
async def test_ws_client_carries_cookies_between_handshakes() -> None:
    seen: asyncio.Queue[str | None] = asyncio.Queue()

    def process_response(connection: Any, request: Any, response: Any) -> Any:
        response.headers["Set-Cookie"] = "affinity=old; Path=/"
        response.headers["Set-Cookie"] = "flavor=blue; HttpOnly"
        response.headers["Set-Cookie"] = "affinity=new; Path=/"
        response.headers["Set-Cookie"] = "malformed"
        return response

    async def handler(ws: Any) -> None:
        seen.put_nowait(ws.request.headers.get("Cookie"))
        await ws.close()

    store = MemoryAcpCookieStore()
    async with serve(handler, "127.0.0.1", 0, process_response=process_response) as server:
        port = server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}"
        transport = await create_websocket_stream(url, cookie_store=store)
        try:
            assert await asyncio.wait_for(seen.get(), timeout=1) is None
        finally:
            await transport.close()

        transport = await create_websocket_stream(url, cookie_store=store)
        try:
            cookies = SimpleCookie(await asyncio.wait_for(seen.get(), timeout=1))
            assert {name: cookie.value for name, cookie in cookies.items()} == {"affinity": "new", "flavor": "blue"}
        finally:
            await transport.close()

"""Starlette application for ACP over Streamable HTTP and WebSocket.

Run the application directly or mount it under another ASGI application.
Use an HTTP/2-capable ASGI server for Streamable HTTP.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

from .._jsonrpc import error_response
from ..exceptions import RequestError
from ..ws.server import handle_websocket
from .protocol import _DRAIN_HEADER, ACP_ENDPOINT_PATH, CONNECTION_ID_HEADER, CONTENT_TYPE_SSE, SESSION_ID_HEADER
from .server import AcpServer, AgentFactory

if TYPE_CHECKING:
    from ..experimental.negotiation import AgentProtocolRouter

__all__ = ["create_asgi_app"]


def create_asgi_app(
    agent_factory: AgentFactory | AgentProtocolRouter,
    *,
    path: str = ACP_ENDPOINT_PATH,
    use_unstable_protocol: bool = False,
) -> Starlette:
    """Create a Starlette app with one agent instance per connection.

    The app handles POST/GET/DELETE and WebSocket at ``path`` (default: /acp).
    The path is relative to any parent mount. When mounting the app, enter its
    lifespan from the parent lifespan too.
    """
    server = AcpServer(agent_factory, use_unstable_protocol=use_unstable_protocol)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await server.close()

    async def websocket(websocket: WebSocket) -> None:
        await handle_websocket(agent_factory, websocket, use_unstable_protocol=use_unstable_protocol)

    return Starlette(
        routes=[
            Route(path, partial(_post, server), methods=["POST"]),
            Route(path, partial(_get, server), methods=["GET"]),
            Route(path, partial(_delete, server), methods=["DELETE"]),
            WebSocketRoute(path, websocket),
        ],
        lifespan=lifespan,
    )


async def _post(server: AcpServer, request: Request) -> Response:
    try:
        message = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse(error_response(RequestError.parse_error()), status_code=400)
    return await server._handle_post(
        message,
        drain=request.headers.get(_DRAIN_HEADER) == "1",
        content_type=request.headers.get("content-type"),
        connection_id=request.headers.get(CONNECTION_ID_HEADER),
        session_id=request.headers.get(SESSION_ID_HEADER),
    )


async def _get(server: AcpServer, request: Request) -> Response:
    if request.headers.get("upgrade", "").lower() == "websocket":
        return JSONResponse({"error": "WebSocket upgrade must use the ws scope"}, status_code=400)
    accept = request.headers.get("accept", "")
    if CONTENT_TYPE_SSE not in accept and "*/*" not in accept:
        return JSONResponse({"error": "Accept must include text/event-stream"}, status_code=406)
    return server.handle_get(
        connection_id=request.headers.get(CONNECTION_ID_HEADER),
        session_id=request.headers.get(SESSION_ID_HEADER),
    )


async def _delete(server: AcpServer, request: Request) -> Response:
    return await server.handle_delete(connection_id=request.headers.get(CONNECTION_ID_HEADER))

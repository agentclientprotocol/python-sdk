"""Compatibility re-exports for historical imports.

The project now keeps implementation in dedicated modules mirroring the
agent-client-protocol Rust structure, but external callers may still import
from ``acp.core``. Keep the surface API stable by forwarding to the new homes.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from typing import Any

from .agent.connection import AgentSideConnection
from .client.connection import ClientSideConnection
from .connection import Connection, JsonValue, MethodHandler
from .exceptions import RequestError
from .interfaces import Agent, Client

__all__ = [
    "DEFAULT_STDIO_BUFFER_LIMIT_BYTES",
    "Agent",
    "AgentSideConnection",
    "Client",
    "ClientSideConnection",
    "Connection",
    "JsonValue",
    "MethodHandler",
    "RequestError",
    "connect_to_agent",
    "run_agent",
]

# Default to 50MB for agent/client data transfer.
# The original stdio_streams default is 64KB, which is not large
# enough for multimodal use-cases.
DEFAULT_STDIO_BUFFER_LIMIT_BYTES = 50 * 1024 * 1024


async def run_agent(
    agent: Agent,
    input_stream: Any = None,
    output_stream: Any = None,
    *,
    use_unstable_protocol: bool = False,
    stdio_buffer_limit_bytes: int = DEFAULT_STDIO_BUFFER_LIMIT_BYTES,
    **connection_kwargs: Any,
) -> None:
    """Run an ACP agent over the given input/output streams.

    This is a convenience function that creates an :class:`AgentSideConnection`
    and starts listening for incoming messages.

    Args:
        agent: The agent implementation to run.
        input_stream: The (client) input stream to write to (defaults: ``sys.stdout``).
        output_stream: The (client) output stream to read from (defaults: ``sys.stdin``).
        use_unstable_protocol: Whether to enable unstable protocol features.
        stdio_buffer_limit_bytes: Buffer limit for the stdin reader, used only when both
            streams are omitted (defaults: ``DEFAULT_STDIO_BUFFER_LIMIT_BYTES``, 50 MiB).
        **connection_kwargs: Additional keyword arguments to pass to the
            :class:`AgentSideConnection` constructor.
    """
    from .stdio import _owned_stdio_streams

    streams = (
        _owned_stdio_streams(stdio_buffer_limit_bytes)
        if input_stream is None and output_stream is None
        else nullcontext((output_stream, input_stream))
    )
    async with streams as (reader, writer):
        conn = AgentSideConnection(
            agent,
            writer,
            reader,
            listening=False,
            use_unstable_protocol=use_unstable_protocol,
            **connection_kwargs,
        )
        try:
            await conn.listen()
        finally:
            await asyncio.shield(conn.close())


def connect_to_agent(
    client: Client,
    input_stream: Any,
    output_stream: Any = None,
    *,
    use_unstable_protocol: bool = False,
    **connection_kwargs: Any,
) -> ClientSideConnection:
    """Create a ClientSideConnection to an ACP agent.

    Two forms are supported:

    * **Byte streams (stdio):** pass ``input_stream`` (an ``asyncio.StreamWriter``)
      and ``output_stream`` (an ``asyncio.StreamReader``).
    * **Message transport (HTTP/WebSocket):** pass a single
      :class:`~acp._transport.Transport` as ``input_stream`` and leave
      ``output_stream`` as ``None``.

    Args:
        client: The client implementation to use.
        input_stream: The agent input stream (``StreamWriter``) or a ``Transport``.
        output_stream: The agent output stream (``StreamReader``), or ``None`` when
            passing a ``Transport``.
        use_unstable_protocol: Whether to enable unstable protocol features.
        **connection_kwargs: Additional keyword arguments to pass to the
            :class:`ClientSideConnection` constructor.

    Returns:
        A :class:`ClientSideConnection` instance connected to the agent.
    """
    return ClientSideConnection(
        client, input_stream, output_stream, use_unstable_protocol=use_unstable_protocol, **connection_kwargs
    )

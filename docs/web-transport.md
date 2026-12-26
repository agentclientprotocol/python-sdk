# Web Transport

Run ACP remotely over **Streamable HTTP** (`POST` requests + SSE `GET` streams + `DELETE` teardown) or **WebSocket** (full-duplex JSON-RPC text frames) using the optional `[http]` extra and the same `Agent` and `Client` APIs.

## Installation

```bash
pip install "agent-client-protocol[http]"
```

## Client usage

Pass a Streamable HTTP transport into `connect_to_agent`:

```python
from acp import PROTOCOL_VERSION, connect_to_agent
from acp.http import create_http_stream
from acp.schema import TextContentBlock

transport = create_http_stream("http://localhost:8000/acp")
conn = connect_to_agent(my_client, transport)
await conn.initialize(protocol_version=PROTOCOL_VERSION)
session = await conn.new_session(cwd="/tmp", mcp_servers=[])
await conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="Hello!")])
await conn.close()
await transport.close()
```

Or connect over WebSocket:

```python
from acp import PROTOCOL_VERSION, connect_to_agent
from acp.schema import TextContentBlock
from acp.ws import create_websocket_stream

transport = await create_websocket_stream("ws://localhost:8000/acp")
conn = connect_to_agent(my_client, transport)
await conn.initialize(protocol_version=PROTOCOL_VERSION)
session = await conn.new_session(cwd="/tmp", mcp_servers=[])
await conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="Hello!")])
await conn.close()
await transport.close()
```

Both transports also support `load_session()` and `resume_session()` when advertised by the agent, streaming replay updates over the connection channel before switching to live session traffic.

On Streamable HTTP, a `session/fork` reply arrives on the connection stream, even if the fork fails. The request’s `sessionId` identifies the source session, not the reply stream.

### Closing an HTTP session

With compatible Python HTTP peers, `await conn.close_session(session_id)` lets the server end that session's SSE GET after delivering the close reply, outstanding replies and queued messages. Keep awaiting pending prompts, which can finish after the close reply. Other sessions and `session/list` remain usable on the same connection.

You can load or resume the same ID while the old GET finishes. If you issued several concurrent closes for that ID, await all their replies before reattaching. A duplicate close can return on the connection stream before the original reply reaches the session reader.

HTTP 202 only acknowledges the POST. The RPC result determines whether to drain. A `session/close` error with code `-32002` (unknown session) also releases the stream and still reaches the caller as `RequestError`. Other errors, including `-32602`, leave the stream open. Neither `session/cancel` nor `session/delete` triggers this cleanup.

The Python client and ASGI server use an experimental HTTP extension, `Acp-Python-Session-Drain: 1`. The client offers it on `initialize`, the server echoes it, and the client confirms it when closing a session with an active reader. The client retires that reader when it receives success or `-32002` on the reader itself. If the server saw the offer but no confirmation, it replies on the connection stream and leaves the GET open.

Older peers and proxies that strip the header fall back to reusing the session GET. It can stay open until the connection closes. Forward the header in both directions to enable cleanup. This header is specific to the Python SDK.

## Server usage

`create_asgi_app` creates a Starlette app serving both Streamable HTTP and WebSocket at `/acp` (or a custom `path`), instantiating one agent per connection:

```python
from acp.http.asgi import create_asgi_app

app = create_asgi_app(lambda conn: MyAgent())
```

Pass an `AgentProtocolRouter` to serve v2 or negotiate v1 and v2 on the same endpoint:

```python
from acp.experimental import AgentProtocolRouter
from acp.http.asgi import create_asgi_app

app = create_asgi_app(
    AgentProtocolRouter(
        v1=lambda conn: V1Agent(conn),
        v2=lambda conn: V2Agent(conn),
    )
)
```

When mounting `app` inside another Starlette application, enter `acp_app.router.lifespan_context(acp_app)` from the parent lifespan so active connections close cleanly on shutdown.

Each connection stream and each session stream accepts one active SSE GET. An overlapping GET for the same stream receives HTTP 409 Conflict. A new reader can attach once the existing one disconnects.

### Serving with HTTP/2

HTTP/2 is recommended for Streamable HTTP so concurrent `POST` requests and SSE streams multiplex cleanly over one connection. Run `app` behind an HTTP/2-capable ASGI server such as **Hypercorn**, **Daphne**, or **Granian** (or terminate HTTP/2 at a reverse proxy); WebSocket works on any ASGI server, including Uvicorn.

```python
import asyncio
import hypercorn.asyncio
from hypercorn.config import Config

config = Config()
config.bind = ["localhost:8000"]
config.alpn_protocols = ["h2", "http/1.1"]
asyncio.run(hypercorn.asyncio.serve(app, config))
```

See [`examples/http_server.py`](https://github.com/agentclientprotocol/python-sdk/blob/main/examples/http_server.py), [`examples/http_client.py`](https://github.com/agentclientprotocol/python-sdk/blob/main/examples/http_client.py), and [`examples/ws_client.py`](https://github.com/agentclientprotocol/python-sdk/blob/main/examples/ws_client.py) for complete runnable scripts.

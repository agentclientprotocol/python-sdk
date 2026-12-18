# API Reference

Core public entrypoints for building and driving ACP agents and clients. Generated Pydantic schema models live in `acp.schema` (v1) and `acp.experimental.v2.schema` (v2).

## Core (v1)

::: acp.core.run_agent

::: acp.core.connect_to_agent

::: acp.stdio.spawn_agent_process

::: acp.stdio.spawn_client_process

With `listening=False`, the first `AgentSideConnection.listen()` starts the receive loop.
Concurrent calls join the same loop, whether it started automatically or manually.
Cancelling a call returns normally for that waiter only. Use `await connection.close()` to stop receiving
and release all listeners without waiting for the peer to disconnect. This applies to
both v1 and experimental v2.

Each stream observer registered through `observers=` or `Connection.add_observer()`
receives its own snapshot of the incoming or outgoing JSON-RPC message. For example,
redacting a nested field in one observer's `event.message` leaves the original
message and other observers' snapshots unchanged.

::: acp.agent.connection.AgentSideConnection
    options:
      members:
        - __init__
        - listen
        - session_update
        - request_permission
        - ext_method
        - ext_notification
        - close

::: acp.client.connection.ClientSideConnection
    options:
      members:
        - __init__
        - initialize
        - new_session
        - load_session
        - resume_session
        - prompt
        - cancel
        - ext_method
        - ext_notification
        - close

## Protocol v2 (Preview) & Negotiation

::: acp.experimental.negotiation.AgentProtocolRouter
    options:
      members:
        - __init__
        - connect
        - run

::: acp.experimental.v2.agent.run_agent

::: acp.experimental.v2.client.connect_to_agent

## Web Transport (`[http]`)

::: acp.http.client.create_http_stream

::: acp.http.asgi.create_asgi_app

::: acp.ws.client.create_websocket_stream

## Contrib Utilities

::: acp.contrib.session_state.SessionAccumulator
    options:
      members:
        - apply
        - snapshot
        - subscribe
        - reset

::: acp.contrib.tool_calls.ToolCallTracker
    options:
      members:
        - start
        - progress
        - append_stream_text
        - view
        - tool_call_model
        - forget

::: acp.contrib.permissions.PermissionBroker
    options:
      members:
        - request_for

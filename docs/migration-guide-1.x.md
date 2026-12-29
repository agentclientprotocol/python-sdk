# Migrating to ACP Python SDK 1.x

Key breaking and behavioral changes when upgrading across `1.x` releases (`0.12.x` → `1.0.0` → `1.1.0` → `1.2.0`).

## 0.12.x to 1.0.0

### 1. Construct `acp.schema` models directly

`acp.helpers` and its top-level builder functions (`text_block`, `update_agent_message_text`, `start_tool_call`, and friends) were removed. Instantiate generated models from `acp.schema` directly — discriminator fields such as `type` and `sessionUpdate` have defaults:

```python
from acp.schema import AgentMessageChunk, TextContentBlock, ToolCallStart

chunk = AgentMessageChunk(content=TextContentBlock(text="Hello"))
tool_call = ToolCallStart(tool_call_id="call-1", title="Read file", kind="read", status="in_progress")
```

### 2. Update authentication and schema types

- `EnvVarAuthMethod` was replaced by `TerminalAuthMethod`.
- `ToolCall` and `ToolCallUpdate` gained an optional programmatic `name` field.
- Accepted elicitation responses validate content strictly against `acp.schema` models.

### 3. Install the `[http]` extra for web transports

Streamable HTTP and WebSocket transports moved to Starlette and `httpx2[http2]` under the optional `http` extra:

```bash
pip install "agent-client-protocol[http]"
```

See [Web Transport](web-transport.md) for current client and ASGI server usage.

## 1.0.x to 1.1.0

Changes in `1.1.0` primarily affect **unstable** protocol features updated by the upstream `schema-v1.35.0` release:

### 1. Move MCP-over-ACP to stateless `mcp_message`

`connect_mcp` and `disconnect_mcp` were removed. Unstable MCP-over-ACP now uses stateless `mcp_message` requests and `notify_mcp` notifications keyed by `server_id` and `request_id`:

```python
from uuid import uuid4

from acp.schema import McpErrorResponse

response = await conn.mcp_message(
    server_id="project-tools",
    request_id=uuid4().hex,
    method="tools/list",
    params={},
)
if isinstance(response, McpErrorResponse):
    print("MCP error:", response.error)
```

See [Stateless MCP-over-ACP](protocol-features.md#stateless-mcp-over-acp) for the full handshake and metadata keys.

### 2. Remove dropped unstable methods

- Next edit suggestions (`start_nes`, `suggest_nes`, `close_nes`, `accept_nes`, `reject_nes`) and document notifications (`did_open`, `did_change`, `did_close`, `did_save`, `did_focus`) were removed.
- `PlanUpdateFile` was removed alongside the schema's `file` plan update variant.

### 3. Expect stricter validation on local models and `mcpServers`

- Passing an invalid local Pydantic model instance inside a list field now raises `ValidationError` instead of being silently dropped.
- A malformed entry in `session/new`'s `mcpServers` list now raises `ValidationError` instead of being skipped.

## 1.1.x to 1.2.0

### 1. Pass `WIRE_VALIDATION_CONTEXT` when parsing wire payloads manually

Lenient wire fallback (`x-deserialize-default-on-error`) is now opt-in instead of running on every model construction. SDK transports and RPC handlers pass the wire context automatically, while direct `Model(...)` and `model_validate(...)` calls raise `ValidationError` on invalid input.

If your code deserializes untrusted ACP wire payloads directly, pass `context=WIRE_VALIDATION_CONTEXT`:

```python
from acp import WIRE_VALIDATION_CONTEXT
from acp.schema import SessionNotification

notification = SessionNotification.model_validate(payload, context=WIRE_VALIDATION_CONTEXT)
```

### 2. Replace removed unstable `usage` fields

Upstream `schema-v1.39.1` and `schema-v2.0.0-beta.9` removed `PromptResponse.usage` (v1) and `IdleSessionStateUpdate.usage` (v2) in favor of `SessionUpdateTokenUsage` (v1) and `TokenUsageUpdate` (v2). Because Pydantic ignores extra fields by default, passing `usage=...` no longer populates `.usage` and raises `AttributeError` when accessed later.

In v1, enable `use_unstable_protocol=True` on both connections. A client that handles
`SessionUpdateTokenUsage` in its `session_update` callback opts in during initialization:

```python
from acp import PROTOCOL_VERSION, schema

await conn.initialize(
    protocol_version=PROTOCOL_VERSION,
    client_capabilities=schema.ClientCapabilities(
        session=schema.ClientSessionCapabilities(token_usage=schema.TokenUsageCapabilities())
    ),
)
```

On the agent, save the `client_capabilities` received by `initialize` for that connection.
Send a separate update for each completed model call only if the client advertised
`session.tokenUsage`. An empty object means support. An omitted or null value does not.

```python
session = client_capabilities.session if client_capabilities is not None else None
if session is not None and session.token_usage is not None:
    await conn.session_update(
        session_id=session_id,
        update=schema.SessionUpdateTokenUsage(
            usage=schema.Usage(input_tokens=30, output_tokens=12, total_tokens=42),
        ),
    )
```

### 3. Opt in to piped `stderr` when spawning stdio subprocesses

`spawn_agent_process`, `spawn_client_process`, and `spawn_stdio_transport` now inherit the parent's `stderr` by default instead of opening an unread pipe that can deadlock noisy child processes. Callers that read `proc.stderr` must request a pipe explicitly:

```python
async with spawn_agent_process(
    client,
    command,
    *args,
    transport_kwargs={"stderr": asyncio.subprocess.PIPE},
) as (conn, proc):
    ...
```

### 4. Protocol edge-case alignments

- Unimplemented request stubs inherited from `acp.Agent` or `acp.Client` now return JSON-RPC method-not-found (`-32601`) rather than silently succeeding or raising locally (except `terminal/*`, which still returns an empty result).
- Explicit `None` fields on v1 session update patches are now preserved on the wire to clear values; see [Session update patches](protocol-features.md#session-update-patches).

## Verify after upgrading

```bash
make check
make test
```

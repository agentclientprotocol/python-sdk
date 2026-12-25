# Protocol Features (v1)

The stable v1 bindings track [`schema-v1.39.1`](https://github.com/agentclientprotocol/agent-client-protocol/releases/tag/schema-v1.39.1). Handlers and connection methods accept expanded snake_case parameters, and extra keyword arguments serialize into JSON-RPC `_meta`.

## Unstable protocol methods

Core session, authentication, filesystem, and terminal methods work out of the box, including `session/delete` (`delete_session`), `session/options` (`session_options`), `session/set_title` (`set_session_title`), `logout`, `auth/status` (`auth_status`), and `auth/status_update` (`auth_status_update`). Unstable protocol methods—such as session `fork`/`archive`/`unarchive`/`status`, `providers/*`, `quota/status`, `quota/status_update`, elicitation, and `mcp/message`—are enabled on the receiving connection by passing `use_unstable_protocol=True`:

```python
await run_agent(MyAgent(), use_unstable_protocol=True)
```

Check the peer's advertised capabilities from `initialize` before calling optional or unstable methods. Unimplemented request handlers return JSON-RPC method-not-found (`-32601`).

## Session notices

When a client advertises `ClientCapabilities(session=ClientSessionCapabilities(notices=NoticeCapabilities()))`, agents can send live advisory notices outside session history:

```python
from acp.schema import SessionUpdateNotice

await client.session_update(
    session_id=session_id,
    update=SessionUpdateNotice(
        severity="warning",
        title="Context is nearly full",
        description="Start a new session soon.",
    ),
)
```

`title` must be non-empty; `severity` accepts `"info"`, `"warning"`, `"error"`, and custom string values.

## Stateless MCP-over-ACP

The unstable MCP binding targets **MCP 2026-07-28**. When an agent advertises `mcpCapabilities.acp`, a client can pass `AcpMcpServer(name=..., server_id=...)` during session setup after registering its `mcp_message` handler.

Agents send `mcp_message` requests with a fresh string `request_id` per operation and MCP metadata in `params["_meta"]`:

```python
from uuid import uuid4
from acp import McpErrorResponse

response = await conn.mcp_message(
    server_id="project-tools",
    request_id=uuid4().hex,
    method="tools/list",
    params={
        "_meta": {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        },
    },
)
if isinstance(response, McpErrorResponse):
    handle_mcp_error(response.error)
else:
    use_mcp_result(response.result)
```

Providers return `McpResultResponse(result=...)` or `McpErrorResponse(error=McpError(code=..., message=...))` and can send in-flight progress via `notify_mcp(...)` with matching `server_id` and `request_id`. Outer ACP failures raise `RequestError`; inner MCP errors stay inside `McpErrorResponse.error`.

Run `uv run python examples/mcp_over_acp.py` for a full local example.

## Request cancellation

Connections handle `$/cancel_request` automatically:

- Cancelling a task awaiting an outgoing request sends a best-effort `$/cancel_request` to the peer and raises `asyncio.CancelledError` locally.
- Receiving `$/cancel_request` cancels the handler task; if the handler catches `asyncio.CancelledError` and returns a value, that result is sent back, otherwise the peer receives `-32800` (`Request cancelled`).

### Cancel pending permissions for one session

`conn.cancel(session_id)` sends `session/cancel` to stop a prompt turn. [The v1 cancellation rules](https://github.com/agentclientprotocol/agent-client-protocol/blob/5ae7a2a51d74f0856c2d4264db21bd23ef3c93fd/docs/protocol/v1/cancellation.mdx#L42) also require the client to answer every pending `session/request_permission` in that session with `cancelled`. Don't wait for the agent to send `$/cancel_request`.

Wire the Stop button to `client.cancel_turn(conn, session_id)`. Give each dialog its own future and group them by `session_id`, since sessions can reuse a `tool_call_id`. Resolve the futures **before** awaiting the send. This preserves earlier choices and ignores clicks that arrive while the notification is in flight.

Save this example as `permissions.py` and run `uv run python permissions.py` from the SDK checkout. The demo simulates two active sessions. Replace `show_dialog` with your UI's function that displays the options, calls `select` on the asyncio event loop when the user clicks, and returns a function to close the dialog.

```python
import asyncio
from collections.abc import Callable
from typing import Any

from acp import Agent, Client, PromptResponse, RequestPermissionResponse, connect_to_agent
from acp._transport import memory_transport_pair
from acp.agent.connection import AgentSideConnection
from acp.schema import AllowedOutcome, DeniedOutcome, PermissionOption, TextContentBlock, ToolCallUpdate

Select = Callable[[PermissionOption], None]
Close = Callable[[], None]
ShowDialog = Callable[[str, ToolCallUpdate, list[PermissionOption], Select], Close]


class PermissionClient(Client):
    def __init__(self, show_dialog: ShowDialog) -> None:
        self.show_dialog = show_dialog
        self.pending: dict[str, set[asyncio.Future[PermissionOption | None]]] = {}

    async def request_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **kwargs: Any
    ) -> RequestPermissionResponse:
        choice: asyncio.Future[PermissionOption | None] = asyncio.get_running_loop().create_future()

        def select(option: PermissionOption) -> None:
            if not choice.done():
                choice.set_result(option)

        close = self.show_dialog(session_id, tool_call, options, select)
        pending = self.pending.setdefault(session_id, set())
        pending.add(choice)
        try:
            option = await choice
            if option is None:
                return RequestPermissionResponse(outcome=DeniedOutcome())
            return RequestPermissionResponse(outcome=AllowedOutcome(option_id=option.option_id))
        finally:
            pending.remove(choice)
            if not pending:
                del self.pending[session_id]
            close()

    async def cancel_turn(self, conn: Agent, session_id: str) -> None:
        for choice in self.pending.get(session_id, ()):
            if not choice.done():
                choice.set_result(None)
        await conn.cancel(session_id)


class DemoAgent(Agent):
    def __init__(self) -> None:
        self.cancelled = {"A": asyncio.Event(), "B": asyncio.Event()}

    def on_connect(self, conn: Client) -> None:
        self.conn = conn

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        self.cancelled[session_id].set()

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        async def ask(tool_id: str) -> None:
            reply = await self.conn.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(tool_call_id=tool_id),
                options=[PermissionOption(option_id="allow", name="Allow", kind="allow_once")],
            )
            print(session_id, tool_id, reply.outcome.outcome)

        tools = ["read", "write"] if session_id == "A" else ["read"]
        await asyncio.gather(*(ask(tool) for tool in tools))
        cancelled = self.cancelled[session_id].is_set()
        return PromptResponse(stop_reason="cancelled" if cancelled else "end_turn")


async def main() -> None:
    opened = asyncio.Event()
    dialogs: dict[tuple[str, str], Callable[[], None]] = {}

    def show_dialog(session_id: str, tool: ToolCallUpdate, options: list[PermissionOption], select: Select) -> Close:
        key = (session_id, tool.tool_call_id)
        dialogs[key] = lambda: select(options[0])
        if len(dialogs) == 3:
            opened.set()

        def close() -> None:
            del dialogs[key]

        return close

    agent = DemoAgent()
    client = PermissionClient(show_dialog)
    server, transport = memory_transport_pair()
    async with AgentSideConnection(agent, server), connect_to_agent(client, transport) as conn:
        prompt_a = asyncio.create_task(conn.prompt("A", [TextContentBlock(text="Edit")]))
        prompt_b = asyncio.create_task(conn.prompt("B", [TextContentBlock(text="Read")]))
        await opened.wait()
        late_click = dialogs["A", "read"]
        await client.cancel_turn(conn, "A")
        await agent.cancelled["A"].wait()
        late_click()
        await prompt_a
        dialogs["B", "read"]()
        await prompt_b
        print("Open dialogs:", len(dialogs), "Sessions with pending requests:", len(client.pending))


if __name__ == "__main__":
    asyncio.run(main())
```

Both requests in A print `cancelled` in either order. B's `read` request prints `selected`. Both counts end at zero.

## Extension methods

Implement `ext_method` and `ext_notification` on your `Agent` or `Client` to handle vendor-prefixed `_` methods, and call `conn.ext_method(...)` / `conn.ext_notification(...)` to send them.

# Quickstart

Launch a streaming ACP agent and drive it from an editor or Python process in a few minutes (requires Python 3.10–3.15).

## 1. Install

```bash
pip install agent-client-protocol
# or
uv add agent-client-protocol
```

## 2. Connect the echo agent to a client

`examples/echo_agent.py` is a runnable stdio agent that streams incoming prompt text back as `session/update` notifications:

```bash
python examples/echo_agent.py
```

Point any stdio ACP client (such as Zed, Toad, Lody, or T3 Code) at that command. For example, in Zed's `settings.json`:

```json
{
  "agent_servers": {
    "Echo Agent (Python)": {
      "type": "custom",
      "command": "uv",
      "args": ["run", "/abs/path/to/python-sdk/examples/echo_agent.py"]
    }
  }
}
```

## 3. Drive an agent from Python

Use `spawn_agent_process` to start an agent subprocess over stdio, run a prompt turn, and close both sides cleanly when the context exits:

```python
import asyncio
import sys
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, Client, spawn_agent_process
from acp.schema import DeniedOutcome, RequestPermissionResponse, TextContentBlock


class SimpleClient(Client):
    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any
    ) -> RequestPermissionResponse:
        return RequestPermissionResponse(outcome=DeniedOutcome())

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        print("update:", session_id, update)


async def main() -> None:
    script = Path("examples/echo_agent.py")
    async with spawn_agent_process(SimpleClient(), sys.executable, str(script)) as (conn, _proc):
        await conn.initialize(protocol_version=PROTOCOL_VERSION)
        session = await conn.new_session(cwd=str(script.resolve().parent), mcp_servers=[])
        await conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="Hello from spawn!")])


asyncio.run(main())
```

`spawn_client_process` provides the matching helper when an agent spawns a client subprocess.

## Stream a prompt turn (v1)

Use the connection returned by `connect_to_agent` or `spawn_agent_process`.
After initialization and session setup, subscribe and issue a prompt together:

```python
from acp import PromptRequest, PromptResponse
from acp.schema import TextContentBlock

request = PromptRequest(session_id=session.session_id, prompt=[TextContentBlock(text="Review this diff")])
async with conn.prompt_stream(request) as events:
    async for event in events:
        if isinstance(event, PromptResponse):
            print(event.stop_reason)
        else:
            print(event.session_id, event.update.session_update)
```

Each stream has one reader. It receives session notifications and then one
prompt response, or raises the prompt error after earlier updates. Client
callbacks still run. Different sessions can run concurrently. Updates carry a
session ID but no prompt ID, so a stream cannot overlap another prompt on
that session. Do not start other work that emits updates for it during the turn.

Entering waits for the prompt to be sent. To request cancellation and
receive the final response, call `await conn.cancel(session_id=request.session_id)`
and keep reading. A send failure is raised by the iterator.
Leaving the context early cancels the local task. The existing RPC layer
sends `$/cancel_request` for a pending request. A peer can ignore it, so
wait for the agent to settle before reusing that session. A slow reader
gets a `BufferError` after draining the first `max_pending` queued updates
(default 256). Other sessions and permission handlers keep running.

## 4. Stream tool calls and replies from your own agent

Subclass `acp.Agent`, implement the methods you support, and serve over stdio with `acp.run_agent()`. Generated models populate discriminator fields (`type`, `sessionUpdate`) automatically, and extra keyword arguments serialize into JSON-RPC `_meta`:

```python
import asyncio
from typing import Any
from uuid import uuid4

from acp import PROTOCOL_VERSION, Agent, InitializeResponse, NewSessionResponse, PromptResponse, run_agent
from acp.interfaces import Client
from acp.schema import AgentMessageChunk, TextContentBlock, ToolCallProgress, ToolCallStart


class StatusAgent(Agent):
    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        return NewSessionResponse(session_id=uuid4().hex)

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        await self._conn.session_update(
            session_id=session_id,
            update=ToolCallStart(tool_call_id="call-1", title="Inspect workspace", kind="read", status="in_progress"),
        )
        await self._conn.session_update(
            session_id=session_id,
            update=ToolCallProgress(tool_call_id="call-1", status="completed"),
        )
        await self._conn.session_update(
            session_id=session_id,
            update=AgentMessageChunk(content=TextContentBlock(text="Workspace check complete.")),
        )
        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    asyncio.run(run_agent(StatusAgent()))
```

## Next steps

- Browse [`examples/`](https://github.com/agentclientprotocol/python-sdk/tree/main/examples) for fuller agent, client, HTTP/WebSocket, MCP-over-ACP, and Gemini CLI scripts.
- Continue to [Protocol Features (v1)](protocol-features.md), [Web Transport](web-transport.md), [Protocol v2 (Preview)](experimental-v2.md), or the [API Reference](api-reference.md).

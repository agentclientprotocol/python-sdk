# /// script
# requires-python = ">=3.10,<3.16"
# dependencies = [
#     "agent-client-protocol[http]",
# ]
# ///
"""Connect to a remote ACP agent over WebSocket (experimental).

Start the server first (``uv run examples/http_server.py``), then run this.
For permission requests, enter an option number or press Enter to cancel.
"""

import asyncio
from pathlib import Path
from typing import Any

from acp import connect_to_agent
from acp.interfaces import Client
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallUpdate,
)
from acp.ws import create_websocket_stream


class ExampleClient(Client):
    async def request_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **kwargs: Any
    ) -> RequestPermissionResponse:
        if not options:
            return RequestPermissionResponse(outcome=DeniedOutcome())

        choices = {str(index): option for index, option in enumerate(options, start=1)}
        menu = "\n".join(f"{number}. {option.name!r} ({option.kind})" for number, option in choices.items())
        title = tool_call.title or tool_call.tool_call_id
        prompt = f"Permission for {title!r}\n{menu}\nChoose a number (Enter to cancel): "
        try:
            answer = await asyncio.to_thread(input, prompt)
        except EOFError:
            answer = ""
        selected = choices.get(answer.strip())
        if selected is None:
            return RequestPermissionResponse(outcome=DeniedOutcome())
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=selected.option_id))

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        content = getattr(update, "content", None)
        text = getattr(content, "text", None) if content is not None else None
        if text:
            print(f"<< {text}")

    async def write_text_file(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def read_text_file(self, *args: Any, **kwargs: Any) -> Any:
        return {"content": ""}


async def main() -> None:
    transport = await create_websocket_stream("ws://localhost:8000/acp")
    conn = connect_to_agent(ExampleClient(), transport)
    try:
        init = await conn.initialize(protocol_version=1)
        print(f"initialized (protocol v{init.protocol_version})")
        session = await conn.new_session(cwd=str(Path.cwd()), mcp_servers=[])
        print(f"session: {session.session_id}")
        result = await conn.prompt(
            session_id=session.session_id, prompt=[TextContentBlock(text="hello over websocket")]
        )
        print(f"stop reason: {result.stop_reason}")
    finally:
        await conn.close()
        await transport.close()


if __name__ == "__main__":
    asyncio.run(main())

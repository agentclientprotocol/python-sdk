"""Exercise the TypeScript and Python SDKs in both stdio roles."""

import argparse
import asyncio
import subprocess
from pathlib import Path
from typing import Any

import acp
from acp import schema as v1
from acp.experimental import v2
from acp.experimental.v2 import schema as s2
from acp.transports import spawn_stdio_transport
from e2e.nightly.wire_recorder import (
    HERE,
    PYTHON,
    audit_wire,
    check_exit,
    check_recording,
    check_stderr,
    recorder_command,
    require,
)

SCRIPT = str(HERE / "ts_interop" / "interop.mjs")
TIMEOUT = 30


class V1Client(acp.Client):
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.permissions = 0

    async def session_update(self, session_id: str, update: object, **kwargs: Any) -> None:
        if isinstance(update, v1.AgentMessageChunk) and isinstance(update.content, v1.TextContentBlock):
            self.messages.append(update.content.text)

    async def request_permission(
        self, options: list[v1.PermissionOption], session_id: str, tool_call: v1.ToolCallUpdate, **kwargs: Any
    ) -> v1.RequestPermissionResponse:
        self.permissions += 1
        return v1.RequestPermissionResponse(outcome=v1.AllowedOutcome(option_id=options[0].option_id))


class V2Client(v2.Client):
    def __init__(self) -> None:
        self.updates: list[tuple[str, s2.SessionUpdate]] = []
        self.idle = asyncio.Event()

    async def session_update(self, session_id: str, update: s2.SessionUpdate, **kwargs: Any) -> None:
        self.updates.append((session_id, update))
        if isinstance(update, s2.IdleSessionStateUpdate) and update.stop_reason == "end_turn":
            self.idle.set()


async def python_v1(command: list[str]) -> None:
    client = V1Client()
    async with acp.spawn_agent_process(client, *command, transport_kwargs={"stderr": None}) as (agent, process):
        identity = await agent.initialize(protocol_version=1)
        require(identity.protocol_version == 1, f"unexpected initialize response: {identity}")
        session = await agent.new_session(cwd=str(Path.cwd()), mcp_servers=[])
        await agent.ext_notification("vendor/note", {"value": "python"})
        echoed = await agent.ext_method("vendor/echo", {"check": 1})
        require(echoed == {"echo": {"check": 1}, "note": {"value": "python"}}, f"unexpected echo: {echoed}")
        reply = await agent.prompt(session_id=session.session_id, prompt=[v1.TextContentBlock(text="python echo")])
        require(reply.stop_reason == "end_turn", f"unexpected stop reason: {reply}")
        require(client.messages == ["python echo"] and client.permissions == 1, "expected text and permission callback")
    check_exit(process.returncode, "TS v1 agent and recorder")


async def python_v2(command: list[str]) -> None:
    client = V2Client()
    async with spawn_stdio_transport(*command, stderr=None) as (reader, writer, process):
        agent = v2.ClientSideConnection(client, writer, reader)
        try:
            identity = await agent.initialize(2, s2.Implementation(name="nightly-python", version="1.0.0"))
            require(identity.protocol_version == 2, f"unexpected initialize response: {identity}")
            session = await agent.new_session(cwd=str(Path.cwd()))
            await agent.ext_notification("vendor/note", {"value": "python"})
            echoed = await agent.ext_method("vendor/echo", {"check": 1})
            require(echoed == {"echo": {"check": 1}, "note": {"value": "python"}}, f"unexpected echo: {echoed}")
            reply = await agent.prompt(session.session_id, [s2.TextContentBlock(text="python echo")])
            await client.idle.wait()
            updates = [update for session_id, update in client.updates if session_id == session.session_id]
            require(
                any(
                    isinstance(update, s2.UserMessageUpdate) and update.message_id == reply.message_id
                    for update in updates
                ),
                f"missing user message for {reply.message_id}",
            )
            require(
                any(
                    isinstance(update, s2.AgentMessageChunk)
                    and isinstance(update.content, s2.TextContentBlock)
                    and update.content.text == "python echo"
                    for update in updates
                ),
                "missing agent message",
            )
        finally:
            await agent.close()
    check_exit(process.returncode, "TS v2 agent and recorder")


def run(output: Path) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for mode in ("v1-direct", "v1-dual", "v2-direct", "v2-dual", "downgrade"):
        version = "1" if mode == "downgrade" else mode[1]
        trace = output / f"ts-to-python-{mode}.ndjson"
        stderr = trace.with_suffix(".stderr.log")
        command = recorder_command(trace, stderr, *PYTHON, str(HERE / "tck_agent.py"), mode)
        result = subprocess.run(["node", SCRIPT, "client", version, mode, *command], timeout=TIMEOUT, check=False)  # noqa: S603, S607
        check_stderr(stderr, empty=True)
        check_exit(result.returncode, mode)
        check_recording(trace)
        audit_wire(trace, extensions=True)
        print(f"TypeScript → Python {mode}: passed")

    for version, client in ((1, python_v1), (2, python_v2)):
        trace = output / f"python-to-ts-v{version}.ndjson"
        stderr = trace.with_suffix(".stderr.log")
        command = recorder_command(trace, stderr, "node", SCRIPT, "agent", str(version))
        asyncio.run(asyncio.wait_for(client(command), TIMEOUT))
        check_stderr(stderr, empty=True)
        check_recording(trace)
        audit_wire(trace, extensions=True)
        print(f"Python → TypeScript v{version}: passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)

"""Exercise the TypeScript and Python SDKs across stdio, HTTP, and WebSocket."""

import argparse
import asyncio
import json
import socket
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import uvicorn

import acp
from acp import schema as v1
from acp.experimental import AgentProtocolRouter, v2
from acp.experimental.v2 import schema as s2
from acp.http.asgi import create_asgi_app
from acp.http.client import create_http_stream
from acp.transports import spawn_stdio_transport
from acp.ws.client import create_websocket_stream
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
HTTP_SCRIPT = str(HERE / "ts_interop" / "http_interop.mjs")
TIMEOUT = 30
BIG_UPDATE_BYTES = 1_200_000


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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _HttpV1Agent(acp.Agent):
    durable: ClassVar[dict[str, list[Any]]] = {}
    seq = 0

    def __init__(self) -> None:
        self._conn: Any = None

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> v1.InitializeResponse:
        return v1.InitializeResponse(
            protocol_version=1,
            agent_capabilities=v1.AgentCapabilities(
                load_session=True,
                session_capabilities=v1.SessionCapabilities(
                    fork=v1.SessionForkCapabilities(),
                    title=v1.SessionTitleCapabilities(),
                    resume=v1.SessionResumeCapabilities(),
                ),
            ),
        )

    async def new_session(self, cwd: str, mcp_servers: Any = None, **kwargs: Any) -> v1.NewSessionResponse:
        _HttpV1Agent.seq += 1
        sid = f"py-sess-{_HttpV1Agent.seq}"
        _HttpV1Agent.durable[sid] = []
        return v1.NewSessionResponse(session_id=sid)

    async def set_session_title(self, session_id: str, title: str, **kwargs: Any) -> v1.SetSessionTitleResponse:
        require(session_id in _HttpV1Agent.durable, f"unknown session {session_id}")
        return v1.SetSessionTitleResponse(title=title)

    async def fork_session(self, cwd: str, session_id: str, **kwargs: Any) -> v1.ForkSessionResponse:
        require(session_id in _HttpV1Agent.durable, f"unknown session {session_id}")
        _HttpV1Agent.seq += 1
        fid = f"{session_id}-fork-{_HttpV1Agent.seq}"
        _HttpV1Agent.durable[fid] = []
        return v1.ForkSessionResponse(session_id=fid)

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> v1.LoadSessionResponse:
        for update in _HttpV1Agent.durable[session_id]:
            await self._conn.session_update(session_id=session_id, update=update)
        return v1.LoadSessionResponse()

    async def prompt(self, prompt: list[Any], session_id: str, **kwargs: Any) -> v1.PromptResponse:
        text = prompt[0].text if prompt else ""
        if text == "big":
            await self._conn.session_update(
                session_id=session_id,
                update=v1.AgentMessageChunk(content=v1.TextContentBlock(text="B" * BIG_UPDATE_BYTES)),
            )
            return v1.PromptResponse(stop_reason="end_turn")
        perm = await self._conn.request_permission(
            session_id=session_id,
            tool_call=v1.ToolCallUpdate(tool_call_id="tc-py", title="Confirm from Python"),
            options=[v1.PermissionOption(option_id="allow", name="Allow", kind="allow_once")],
        )
        require(isinstance(perm.outcome, v1.AllowedOutcome), f"unexpected permission outcome: {perm}")
        update = v1.AgentMessageChunk(content=v1.TextContentBlock(text=f"py-echo:{text}"))
        _HttpV1Agent.durable[session_id].append(update)
        await self._conn.session_update(session_id=session_id, update=update)
        return v1.PromptResponse(stop_reason="end_turn")


class _HttpV2Agent:
    durable: ClassVar[set[str]] = set()
    seq = 0

    def __init__(self) -> None:
        self._conn: v2.AgentSideConnection | None = None

    def on_connect(self, conn: v2.AgentSideConnection) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, info: s2.Implementation, **kwargs: Any) -> s2.InitializeResponse:
        return s2.InitializeResponse(
            protocol_version=2,
            info=s2.Implementation(name="nightly-python-http", version="1.0.0"),
            capabilities=s2.AgentCapabilities(session=s2.SessionCapabilities(), quota=s2.QuotaCapabilities()),
        )

    async def quota_status(self, **kwargs: Any) -> s2.QuotaStatusResponse:
        return s2.QuotaStatusResponse(
            pools=[
                s2.QuotaPool(
                    pool_id="plan",
                    state="available",
                    meters=[s2.QuotaMeter(meter_id="5h", used_percent=10.0)],
                )
            ]
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> s2.NewSessionResponse:
        _HttpV2Agent.seq += 1
        sid = f"py-v2-sess-{_HttpV2Agent.seq}"
        _HttpV2Agent.durable.add(sid)
        return s2.NewSessionResponse(session_id=sid)

    async def resume_session(self, session_id: str, cwd: str, **kwargs: Any) -> s2.ResumeSessionResponse:
        require(session_id in _HttpV2Agent.durable, f"unknown v2 session {session_id}")
        return s2.ResumeSessionResponse()

    async def rewind_session(self, session_id: str, cursor_id: str, **kwargs: Any) -> None:
        require(session_id in _HttpV2Agent.durable, f"unknown v2 session {session_id}")
        if self._conn is None:
            raise RuntimeError("agent connection missing")
        await self._conn.session_update(
            session_id=session_id,
            update=s2.SessionRewoundUpdate(cursor_id=cursor_id),
        )


async def _python_http_v1(transport_kind: str, url: str) -> None:
    async def open_stream() -> Any:
        return create_http_stream(url) if transport_kind == "http" else await create_websocket_stream(url)

    client = V1Client()
    stream = await open_stream()
    conn = acp.connect_to_agent(client, stream, use_unstable_protocol=True)
    try:
        init = await conn.initialize(protocol_version=1)
        require(init.protocol_version == 1, f"unexpected initialize response: {init}")
        session = await conn.new_session(cwd=str(Path.cwd()), mcp_servers=[])
        sid = session.session_id
        title = await conn.set_session_title(session_id=sid, title="From Python")
        require(title.title == "From Python", f"unexpected title: {title}")
        forked = await conn.fork_session(cwd=str(Path.cwd()), session_id=sid)
        require(forked.session_id != sid, f"expected forked session id: {forked}")
        reply = await conn.prompt(session_id=sid, prompt=[v1.TextContentBlock(text="hello-ts")])
        require(reply.stop_reason == "end_turn", f"unexpected stop reason: {reply}")
        require(client.permissions == 1 and "ts-echo:hello-ts" in client.messages, "missing TS echo or permission")
        if transport_kind == "ws":
            big_reply = await conn.prompt(session_id=sid, prompt=[v1.TextContentBlock(text="big")])
            require(big_reply.stop_reason == "end_turn", f"unexpected big stop reason: {big_reply}")
            require(any(len(m) == BIG_UPDATE_BYTES for m in client.messages), "missing large WS update")
    finally:
        await conn.close()
        await stream.close()

    client2 = V1Client()
    stream2 = await open_stream()
    conn2 = acp.connect_to_agent(client2, stream2, use_unstable_protocol=True)
    try:
        await conn2.initialize(protocol_version=1)
        await conn2.load_session(cwd=str(Path.cwd()), session_id=sid, mcp_servers=[])
        await asyncio.sleep(0.1)
        require("ts-echo:hello-ts" in client2.messages, f"missing replayed update: {client2.messages}")
    finally:
        await conn2.close()
        await stream2.close()

    client3 = V1Client()
    stream3 = await open_stream()
    conn3 = acp.connect_to_agent(client3, stream3, use_unstable_protocol=True)
    try:
        await conn3.initialize(protocol_version=1)
        await conn3.resume_session(cwd=str(Path.cwd()), session_id=sid, mcp_servers=[])
    finally:
        await conn3.close()
        await stream3.close()


async def _python_http_v2(transport_kind: str, url: str) -> None:
    async def open_stream() -> Any:
        return create_http_stream(url) if transport_kind == "http" else await create_websocket_stream(url)

    client = V2Client()
    stream = await open_stream()
    conn = v2.connect_to_agent(client, stream)
    try:
        init = await conn.initialize(2, s2.Implementation(name="nightly-python-http", version="1.0.0"))
        require(init.protocol_version == 2, f"unexpected initialize response: {init}")
        quota = await conn.quota_status()
        require(bool(quota.pools) and quota.pools[0].pool_id == "plan", f"unexpected quota: {quota}")
        session = await conn.new_session(cwd=str(Path.cwd()))
        sid = session.session_id
        await conn.rewind_session(session_id=sid, cursor_id="cur-1")
        await asyncio.sleep(0.1)
        require(
            any(
                session_id == sid and isinstance(update, s2.SessionRewoundUpdate) and update.cursor_id == "cur-1"
                for session_id, update in client.updates
            ),
            f"missing session_rewound update: {client.updates}",
        )
    finally:
        await conn.close()
        await stream.close()

    client2 = V2Client()
    stream2 = await open_stream()
    conn2 = v2.connect_to_agent(client2, stream2)
    try:
        await conn2.initialize(2, s2.Implementation(name="nightly-python-http", version="1.0.0"))
        await conn2.resume_session(session_id=sid, cwd=str(Path.cwd()))
    finally:
        await conn2.close()
        await stream2.close()


async def _run_http_ws_interop() -> None:
    for version, runner in (("v1", _python_http_v1), ("v2", _python_http_v2)):
        proc = await asyncio.create_subprocess_exec(
            "node",
            HTTP_SCRIPT,
            "server",
            version,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            if proc.stdout is None:
                raise RuntimeError("missing node server stdout")
            line = await asyncio.wait_for(proc.stdout.readline(), TIMEOUT)
            require(bool(line), "node HTTP server exited before reporting port")
            port = json.loads(line.decode())["port"]
            for kind, scheme in (("http", "http"), ("ws", "ws")):
                await asyncio.wait_for(runner(kind, f"{scheme}://127.0.0.1:{port}/acp"), TIMEOUT)
                print(f"Python → TypeScript {version} {kind}: passed")
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.communicate()

    _HttpV1Agent.durable.clear()
    _HttpV2Agent.durable.clear()
    port = _free_port()
    router = AgentProtocolRouter(
        v1=lambda conn: _HttpV1Agent(),
        v2=lambda conn: _HttpV2Agent(),
        use_unstable_protocol=True,
    )
    app = create_asgi_app(router)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        for version in ("v1", "v2"):
            for kind, scheme in (("http", "http"), ("ws", "ws")):
                proc = await asyncio.create_subprocess_exec(
                    "node",
                    HTTP_SCRIPT,
                    "client",
                    version,
                    kind,
                    f"{scheme}://127.0.0.1:{port}/acp",
                )
                rc = await asyncio.wait_for(proc.wait(), TIMEOUT)
                check_exit(rc, f"TypeScript → Python {version} {kind}")
                print(f"TypeScript → Python {version} {kind}: passed")
    finally:
        server.should_exit = True
        await server_task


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

    asyncio.run(_run_http_ws_interop())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)

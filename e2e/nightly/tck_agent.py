"""Deterministic stdio agents for conformance and cross-SDK tests."""

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import acp
from acp import schema as v1
from acp.exceptions import RequestError
from acp.experimental import v2
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema as s2

MODES = ("v1-direct", "v1-dual", "v2-direct", "v2-dual")
CANCEL_PROMPT = "wait_for_cancel"
PERMISSION_PROMPT = "check permission"


def session_not_found(session_id: str) -> RequestError:
    return RequestError(-32002, "Session not found", {"sessionId": session_id})


class Extensions:
    note: dict[str, Any] | None = None

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method != "vendor/echo":
            raise RequestError.method_not_found(method)
        return {"echo": params, "note": self.note}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        if method == "vendor/note":
            self.note = params


class V1Agent(Extensions, acp.Agent):
    def __init__(self) -> None:
        self.sessions: dict[str, asyncio.Event] = {}

    def on_connect(self, conn: acp.Client) -> None:
        self.conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> v1.InitializeResponse:
        return v1.InitializeResponse(protocol_version=acp.PROTOCOL_VERSION)

    async def new_session(self, cwd: str, **kwargs: Any) -> v1.NewSessionResponse:
        session_id = uuid4().hex
        self.sessions[session_id] = asyncio.Event()
        return v1.NewSessionResponse(session_id=session_id)

    async def prompt(
        self,
        session_id: str,
        prompt: list[
            v1.TextContentBlock
            | v1.ImageContentBlock
            | v1.AudioContentBlock
            | v1.ResourceContentBlock
            | v1.EmbeddedResourceContentBlock
        ],
        **kwargs: Any,
    ) -> v1.PromptResponse:
        if session_id not in self.sessions:
            raise session_not_found(session_id)
        cancelled = self.sessions[session_id]
        cancelled.clear()
        texts = [block.text for block in prompt if isinstance(block, v1.TextContentBlock)]
        if texts == [CANCEL_PROMPT]:
            await self.conn.session_update(
                session_id, v1.AgentMessageChunk(content=v1.TextContentBlock(text="waiting"))
            )
            await cancelled.wait()
            return v1.PromptResponse(stop_reason="cancelled")
        if texts == [PERMISSION_PROMPT]:
            tool_call = v1.ToolCallStart(tool_call_id="permission-check", title="Permission check")
            await self.conn.session_update(session_id, tool_call)
            result = await self.conn.request_permission(
                options=[v1.PermissionOption(option_id="allow", name="Allow", kind="allow_once")],
                session_id=session_id,
                tool_call=v1.ToolCallUpdate(tool_call_id=tool_call.tool_call_id),
            )
            approved = isinstance(result.outcome, v1.AllowedOutcome) and result.outcome.option_id == "allow"
            texts = ["permission granted" if approved else "permission declined"]
        for message in texts:
            await self.conn.session_update(session_id, v1.AgentMessageChunk(content=v1.TextContentBlock(text=message)))
        return v1.PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        if session_id in self.sessions:
            self.sessions[session_id].set()


@dataclass
class Session:
    info: s2.SessionInfo
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    turn: asyncio.Task[None] | None = None
    stop_reason: str | None = None
    active: bool = True
    receipts: dict[str, str] = field(default_factory=dict)


class V2Agent(Extensions, v2.Agent):
    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}

    def on_connect(self, conn: v2.Client) -> None:
        self.conn = conn

    def session(self, session_id: str) -> Session:
        try:
            return self.sessions[session_id]
        except KeyError:
            raise session_not_found(session_id) from None

    async def initialize(self, protocol_version: int, **kwargs: Any) -> s2.InitializeResponse:
        return s2.InitializeResponse(
            protocol_version=v2.PROTOCOL_VERSION,
            info=s2.Implementation(name="nightly-agent", version="1.0.0"),
            capabilities=s2.AgentCapabilities(session=s2.SessionCapabilities()),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[object] | None = None,
        **kwargs: Any,
    ) -> s2.NewSessionResponse:
        if mcp_servers or not Path(cwd).is_absolute():
            raise RequestError.invalid_params()
        session_id = uuid4().hex
        self.sessions[session_id] = Session(
            s2.SessionInfo(session_id=session_id, cwd=cwd, additional_directories=additional_directories)
        )
        return s2.NewSessionResponse(session_id=session_id)

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **kwargs: Any
    ) -> s2.ListSessionsResponse:
        if cursor or (cwd is not None and not Path(cwd).is_absolute()):
            raise RequestError.invalid_params()
        return s2.ListSessionsResponse(
            sessions=[session.info for session in self.sessions.values() if cwd is None or session.info.cwd == cwd]
        )

    async def resume_session(
        self, session_id: str, replay_from: s2.ReplayFromStartVariant | s2.OtherReplayFrom | None = None, **kwargs: Any
    ) -> s2.ResumeSessionResponse:
        session = self.session(session_id)
        if isinstance(replay_from, s2.OtherReplayFrom):
            raise RequestError.invalid_params()
        session.active = True
        if replay_from is not None:
            await self.conn.session_update(session_id, s2.SessionReplayComplete())
        await self.conn.session_update(session_id, s2.SessionInfoUpdate(title=session.info.title))
        if session.turn is not None and not session.turn.done():
            await self.conn.session_update(session_id, s2.RunningSessionStateUpdate())
        else:
            await self.conn.session_update(session_id, s2.IdleSessionStateUpdate(stop_reason=session.stop_reason))
        return s2.ResumeSessionResponse()

    async def close_session(self, session_id: str, **kwargs: Any) -> s2.CloseSessionResponse:
        session = self.sessions.get(session_id)
        if session is not None:
            session.active = False
            if session.turn is not None and not session.turn.done():
                session.cancel.set()
                await session.turn
        return s2.CloseSessionResponse()

    async def prompt(
        self, session_id: str, prompt: list[s2.ContentBlock], idempotency_key: str | None = None, **kwargs: Any
    ) -> s2.PromptResponse:
        session = self.session(session_id)
        if not session.active:
            raise session_not_found(session_id)
        if idempotency_key is not None and idempotency_key in session.receipts:
            return s2.PromptResponse(message_id=session.receipts[idempotency_key])
        if any(not isinstance(block, s2.TextContentBlock | s2.ResourceContentBlock) for block in prompt):
            raise RequestError.invalid_params()
        message_id = uuid4().hex
        if idempotency_key is not None:
            session.receipts[idempotency_key] = message_id
        session.turn = asyncio.create_task(self.run_turn(session, session.turn, message_id, prompt))
        return s2.PromptResponse(message_id=message_id)

    async def run_turn(
        self, session: Session, previous: asyncio.Task[None] | None, message_id: str, prompt: list[s2.ContentBlock]
    ) -> None:
        if previous is not None:
            await previous
        session_id = session.info.session_id
        await self.conn.session_update(session_id, s2.UserMessageUpdate(message_id=message_id, content=prompt))
        await self.conn.session_update(session_id, s2.RunningSessionStateUpdate())
        texts = [block.text for block in prompt if isinstance(block, s2.TextContentBlock)]
        if texts == [CANCEL_PROMPT]:
            await session.cancel.wait()
        else:
            response_id = uuid4().hex
            for message in texts:
                await self.conn.session_update(
                    session_id, s2.AgentMessageChunk(message_id=response_id, content=s2.TextContentBlock(text=message))
                )
        session.stop_reason = "cancelled" if session.cancel.is_set() else "end_turn"
        session.cancel.clear()
        await self.conn.session_update(session_id, s2.IdleSessionStateUpdate(stop_reason=session.stop_reason))

    async def cancel_session(self, session_id: str, **kwargs: Any) -> None:
        session = self.sessions.get(session_id)
        if session is not None and session.active and session.turn is not None and not session.turn.done():
            session.cancel.set()

    async def shutdown(self) -> None:
        turns = [session.turn for session in self.sessions.values() if session.turn is not None]
        for turn in turns:
            turn.cancel()
        if turns:
            await asyncio.gather(*turns, return_exceptions=True)


async def serve(mode: str) -> None:
    agent_v1 = V1Agent()
    agent_v2 = V2Agent()
    try:
        if mode == "v1-direct":
            await acp.run_agent(agent_v1)
        elif mode == "v2-direct":
            await v2.run_agent(agent_v2)
        else:
            router = AgentProtocolRouter(
                v1=lambda conn: agent_v1,
                v2=(lambda conn: agent_v2) if mode != "downgrade" else None,
            )
            await router.run()
    finally:
        await agent_v2.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "downgrade"))
    parser.add_argument("--stderr-dir", type=Path)
    args = parser.parse_args()
    if args.stderr_dir is not None:
        with (args.stderr_dir / f"agent-{uuid4().hex}.stderr.log").open("wb") as stderr:
            os.dup2(stderr.fileno(), sys.stderr.fileno())
    asyncio.run(serve(args.mode))

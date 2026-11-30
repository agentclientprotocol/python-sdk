"""Exercise the pinned Rust SDK's yopo client and Testy agent over stdio."""

import argparse
import asyncio
import signal
import subprocess
from pathlib import Path
from typing import Any

import acp
from acp import schema as v1
from e2e.nightly.tck_agent import PERMISSION_PROMPT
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

TIMEOUT = 30
CALLBACKS = (
    "session/request_permission",
    "fs/write_text_file",
    "fs/read_text_file",
    "terminal/create",
    "terminal/output",
    "terminal/wait_for_exit",
    "terminal/kill",
    "terminal/release",
)


class TestyClient(acp.Client):
    """Serve deterministic file and terminal callbacks in memory."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.terminal: str | None = None
        self.messages: list[str] = []

    async def session_update(self, session_id: str, update: object, **kwargs: Any) -> None:
        if isinstance(update, v1.AgentMessageChunk) and isinstance(update.content, v1.TextContentBlock):
            self.messages.append(update.content.text)

    async def request_permission(
        self, options: list[v1.PermissionOption], session_id: str, tool_call: v1.ToolCallUpdate, **kwargs: Any
    ) -> v1.RequestPermissionResponse:
        option = next(option for option in options if option.kind == "allow_once")
        return v1.RequestPermissionResponse(outcome=v1.AllowedOutcome(option_id=option.option_id))

    async def create_elicitation(
        self, message: str, mode: v1.ElicitationMode, **kwargs: Any
    ) -> v1.DeclineElicitationResponse:
        return v1.DeclineElicitationResponse(action="decline")

    async def write_text_file(
        self, session_id: str, path: str, content: str, **kwargs: Any
    ) -> v1.WriteTextFileResponse:
        self.files[path] = content
        return v1.WriteTextFileResponse()

    async def read_text_file(self, session_id: str, path: str, **kwargs: Any) -> v1.ReadTextFileResponse:
        return v1.ReadTextFileResponse(content=self.files[path])

    async def create_terminal(
        self, session_id: str, command: str, args: list[str] | None = None, **kwargs: Any
    ) -> v1.CreateTerminalResponse:
        require(command == "printf" and args == ["testy terminal\n"], f"unexpected terminal request: {command} {args}")
        self.terminal = "testy"
        return v1.CreateTerminalResponse(terminal_id=self.terminal)

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> v1.TerminalOutputResponse:
        require(self.terminal == terminal_id, f"unknown terminal {terminal_id}")
        return v1.TerminalOutputResponse(
            output="testy terminal\n", truncated=False, exit_status=v1.TerminalExitStatus(exit_code=0)
        )

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> v1.WaitForTerminalExitResponse:
        require(self.terminal == terminal_id, f"unknown terminal {terminal_id}")
        return v1.WaitForTerminalExitResponse(exit_code=0)

    async def kill_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> v1.KillTerminalResponse:
        require(self.terminal == terminal_id, f"unknown terminal {terminal_id}")
        return v1.KillTerminalResponse()

    async def release_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> v1.ReleaseTerminalResponse:
        require(self.terminal == terminal_id, f"unknown terminal {terminal_id}")
        self.terminal = None
        return v1.ReleaseTerminalResponse()


def rust_to_python(yopo: Path, output: Path) -> None:
    trace = output / "rust-to-python.ndjson"
    stderr = trace.with_suffix(".stderr.log")
    command = recorder_command(trace, stderr, *PYTHON, str(HERE / "tck_agent.py"), "v1-direct")
    with (output / "yopo.stderr.log").open("wb") as diagnostics:
        result = subprocess.run(  # noqa: S603
            [str(yopo), PERMISSION_PROMPT, "--", *command],
            stdout=subprocess.PIPE,
            stderr=diagnostics,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
    check_stderr(output / "yopo.stderr.log")
    check_stderr(stderr, empty=True)
    check_exit(result.returncode, "yopo with recorded Python agent")
    require(result.stdout.strip() == "permission granted", f"yopo did not receive approved text: {result.stdout!r}")
    check_recording(trace)
    wire = audit_wire(trace)
    requests = {message.get("method"): message for message in wire["C->A"] if "method" in message}
    responses = {message["id"]: message for message in wire["A->C"] if "result" in message}
    require(responses[requests["session/prompt"]["id"]]["result"]["stopReason"] == "end_turn", "expected end_turn")
    permission = next(message for message in wire["A->C"] if message.get("method") == "session/request_permission")
    approval = next(
        message["result"] for message in wire["C->A"] if message.get("id") == permission["id"] and "result" in message
    )
    require(approval["outcome"] == {"outcome": "selected", "optionId": "allow"}, f"unexpected permission: {approval}")
    print("Rust yopo → Python v1: passed")


async def python_to_rust(testy: Path, output: Path) -> None:
    trace = output / "python-to-rust.ndjson"
    stderr = trace.with_suffix(".stderr.log")
    command = recorder_command(trace, stderr, str(testy), terminate_on_eof=True)
    client = TestyClient()
    async with acp.spawn_agent_process(
        client, *command, use_unstable_protocol=True, transport_kwargs={"stderr": None}
    ) as (agent, process):
        capabilities = v1.ClientCapabilities(
            fs=v1.FileSystemCapabilities(read_text_file=True, write_text_file=True),
            terminal=True,
            elicitation=v1.ElicitationCapabilities(
                form=v1.ElicitationFormCapabilities(), url=v1.ElicitationUrlCapabilities()
            ),
        )
        initialized = await agent.initialize(1, client_capabilities=capabilities)
        require(initialized.protocol_version == 1, f"unexpected initialize response: {initialized}")
        session = await agent.new_session(cwd=str(output))
        echoed = await agent.prompt(session.session_id, [v1.TextContentBlock(text="echo python to rust")])
        require(echoed.stop_reason == "end_turn" and client.messages == ["python to rust"], "Testy echo failed")
        client.messages.clear()
        reply = await agent.prompt(session.session_id, [v1.TextContentBlock(text="callbacks")])
        require(reply.stop_reason == "end_turn", f"unexpected stop reason: {reply}")
        require(client.files == {str(output / "testy-write.txt"): "written by testy\n"}, "file callback failed")
        require(client.terminal is None, "terminal was not released")
        report = "\n".join(client.messages)
        for method in CALLBACKS:
            require(f"{method}: ok " in report, f"{method} failed in Testy report: {report}")

    # Testy stays alive on EOF. The recorder sends SIGTERM after closing its stdin.
    check_exit(process.returncode, "recorded Testy agent", expected=-signal.SIGTERM)
    check_recording(trace, expected=-signal.SIGTERM)
    check_stderr(stderr)
    wire = audit_wire(trace)
    requests = {message.get("method"): message for message in wire["A->C"] if "method" in message}
    results = {message["id"]: message["result"] for message in wire["C->A"] if "result" in message}
    for method in CALLBACKS:
        require(method in requests and requests[method]["id"] in results, f"missing successful {method} on wire")
    print("Python v1 → Rust Testy: passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True, help="directory containing yopo and testy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    binaries = args.bin_dir.resolve()
    rust_to_python(binaries / "yopo", output)
    asyncio.run(asyncio.wait_for(python_to_rust(binaries / "testy", output), TIMEOUT))

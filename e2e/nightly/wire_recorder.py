"""Forward stdio bytes and capture each wire line in a timestamped NDJSON record."""

import argparse
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread
from typing import Any

HERE = Path(__file__).resolve().parent
PYTHON = (sys.executable, "-W", "error::ResourceWarning")


def require(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_stderr(path: Path, *, empty: bool = False) -> None:
    stderr = path.read_text(errors="replace")
    require("ResourceWarning" not in stderr, f"{path}: {stderr}")
    if empty:
        require(not stderr, f"{path}: expected empty stderr, got {stderr!r}")


def check_exit(returncode: int | None, label: str, *, expected: int = 0) -> None:
    require(returncode == expected, f"{label}: expected exit {expected}, got {returncode}")


def audit_wire(path: Path, *, extensions: bool = False) -> dict[str, list[dict[str, Any]]]:
    directions: dict[str, list[dict[str, Any]]] = {"C->A": [], "A->C": []}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        message = json.loads(record["line"])
        require(isinstance(message, dict) and message.get("jsonrpc") == "2.0", f"{path}: {record}")
        directions[record["direction"]].append(message)
    require(all(directions.values()), f"{path}: missing traffic in one direction")
    if extensions:
        methods = {message.get("method") for messages in directions.values() for message in messages}
        client_methods = {message.get("method") for message in directions["C->A"]}
        for method in ("vendor/echo", "vendor/note"):
            require(f"_{method}" in client_methods and method not in methods, f"{path}: expected _{method} on the wire")
    return directions


def check_recording(trace: Path, *, expected: int = 0) -> None:
    status = trace.with_suffix(".exit")
    check_exit(int(status.read_text()) if status.exists() else None, str(trace), expected=expected)


def recorder_command(trace: Path, stderr: Path, *command: str, terminate_on_eof: bool = False) -> list[str]:
    options = ["--terminate-on-eof"] if terminate_on_eof else []
    return [*PYTHON, str(HERE / "wire_recorder.py"), *options, str(trace), str(stderr), "--", *command]


def forward(source: int, target: int, record: Callable[[bytes], None]) -> None:
    pending = bytearray()
    while chunk := os.read(source, 65536):
        head, *rest = chunk.split(b"\n")
        pending.extend(head)
        if rest:
            record(bytes(pending))
            for line in rest[:-1]:
                record(line)
            pending = bytearray(rest[-1])
        data = memoryview(chunk)
        while data:
            data = data[os.write(target, data) :]
    if pending:
        record(bytes(pending))


def proxy(trace: Path, stderr: Path, command: list[str], *, terminate_on_eof: bool) -> int:
    trace.with_suffix(".exit").unlink(missing_ok=True)
    with (
        trace.open("w", encoding="utf-8", buffering=1) as transcript,
        stderr.open("wb") as diagnostics,
        subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics) as child,  # noqa: S603
    ):
        stdin, stdout = child.stdin, child.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("Could not open child stdio")
        lock = Lock()

        def record(direction: str, line: bytes) -> None:
            with lock:
                if not transcript.closed:
                    transcript.write(
                        json.dumps({
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "direction": direction,
                            "line": line.decode("utf-8", errors="backslashreplace"),
                        })
                        + "\n"
                    )

        def send_input() -> None:
            try:
                with suppress(BrokenPipeError):
                    forward(sys.stdin.fileno(), stdin.fileno(), lambda line: record("C->A", line))
            finally:
                stdin.close()
                if terminate_on_eof:
                    child.terminate()

        # The client can leave stdin open after the agent exits. Raw fd reads
        # let this thread block without holding a Python buffered I/O lock.
        feeder = Thread(target=send_input, daemon=True)
        feeder.start()

        def terminate(signum: int, frame: Any) -> None:
            child.send_signal(signum)

        signal.signal(signal.SIGTERM, terminate)
        try:
            forward(stdout.fileno(), sys.stdout.fileno(), lambda line: record("A->C", line))
            returncode = child.wait()
            with lock:
                transcript.close()
            trace.with_suffix(".exit").write_text(f"{returncode}\n")
            if returncode == -signal.SIGTERM:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.raise_signal(signal.SIGTERM)
            return returncode if returncode >= 0 else 128 - returncode
        finally:
            if child.poll() is None:
                child.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminate-on-eof", action="store_true")
    parser.add_argument("trace", type=Path)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.exit(proxy(args.trace, args.stderr, args.command, terminate_on_eof=args.terminate_on_eof))

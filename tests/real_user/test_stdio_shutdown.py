import asyncio
import asyncio.subprocess as aio_subprocess
import contextlib
import json
import signal
import sys
import textwrap

import pytest

from acp.transports import spawn_stdio_transport


@pytest.mark.asyncio
@pytest.mark.parametrize(("runner", "version"), [("v1", 1), ("v2", 2), ("dual", 1), ("dual", 2)])
@pytest.mark.parametrize("blocking", [True, False], ids=["blocking", "nonblocking"])
async def test_agent_shutdown_after_stdio_eof(runner: str, version: int, blocking: bool) -> None:
    if not blocking and sys.platform == "win32":
        pytest.skip("POSIX nonblocking pipe state")
    script = textwrap.dedent("""
        import asyncio
        import os
        import sys

        from acp import run_agent, schema
        from acp.experimental import v2
        from acp.experimental.negotiation import AgentProtocolRouter

        class V1Agent:
            async def initialize(self, protocol_version, **kwargs):
                return schema.InitializeResponse(protocol_version=protocol_version)

        class V2Agent:
            async def initialize(self, protocol_version, **kwargs):
                return v2.schema.InitializeResponse(
                    protocol_version=protocol_version,
                    info=v2.schema.Implementation(name="test-agent", version="0"),
                )

        async def main():
            runner = sys.argv[1]
            if runner == "v1":
                await run_agent(V1Agent())
            elif runner == "v2":
                await v2.run_agent(V2Agent())
            else:
                await AgentProtocolRouter(v1=lambda _: V1Agent(), v2=lambda _: V2Agent()).run()

        if os.name == "posix":
            blocking = sys.argv[2] == "True"
            os.set_blocking(sys.stdin.fileno(), blocking)
            os.set_blocking(sys.stdout.fileno(), blocking)

        asyncio.run(main())

        assert not sys.stdin.closed
        assert not sys.stdout.closed
        if os.name == "posix":
            assert os.get_blocking(sys.stdin.fileno()) == blocking
            assert os.get_blocking(sys.stdout.fileno()) == blocking
        print("after-shutdown", flush=True)
    """)
    params = {"protocolVersion": version}
    if version == 2:
        params = {"protocolVersion": version, "info": {"name": "test-client", "version": "0"}}
    initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}

    async with spawn_stdio_transport(
        sys.executable,
        "-W",
        "error::ResourceWarning",
        "-c",
        script,
        runner,
        str(blocking),
        stderr=aio_subprocess.PIPE,
    ) as (reader, writer, process):
        writer.write(json.dumps(initialize).encode() + b"\n")
        await writer.drain()
        response = json.loads(await asyncio.wait_for(reader.readline(), timeout=5))
        assert response["id"] == 1
        assert response["result"]["protocolVersion"] == version

    assert process.stderr is not None
    stderr = await asyncio.wait_for(process.stderr.read(), timeout=5)
    assert process.returncode == 0, stderr.decode()
    assert stderr == b"", stderr.decode()
    stdout = await asyncio.wait_for(reader.read(), timeout=5)
    assert stdout.splitlines() == [b"after-shutdown"]


@pytest.mark.asyncio
async def test_agent_shutdown_does_not_hang_on_full_unread_stdout_pipe() -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX pipe backpressure test")
    script = textwrap.dedent("""
        import asyncio
        from acp import run_agent, schema

        class LargeResponseAgent:
            async def initialize(self, protocol_version, **kwargs):
                return schema.InitializeResponse(
                    protocol_version=protocol_version,
                    agent_info=schema.Implementation(name="agent", version="x" * (512 * 1024)),
                )

        asyncio.run(run_agent(LargeResponseAgent()))
    """)
    initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-W",
        "error::ResourceWarning",
        "-c",
        script,
        stdin=aio_subprocess.PIPE,
        stdout=aio_subprocess.PIPE,
        stderr=aio_subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None
    try:
        process.stdin.write(json.dumps(initialize).encode() + b"\n")
        await process.stdin.drain()
        # Let the agent fill the stdout pipe without draining it, then close stdin.
        await asyncio.sleep(0.1)
        process.stdin.close()
        await process.stdin.wait_closed()
        returncode = await asyncio.wait_for(process.wait(), timeout=5)
        stderr = await asyncio.wait_for(process.stderr.read(), timeout=5)
        assert returncode == 0, stderr.decode()
        assert stderr == b"", stderr.decode()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("ignore_terminate", [False, True])
async def test_shutdown_with_unread_stdin(ignore_terminate: bool) -> None:
    if ignore_terminate and sys.platform == "win32":
        pytest.skip("Windows terminate() cannot be ignored")
    script = "import signal, time; "
    if ignore_terminate:
        script += "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    script += "print('ready', flush=True); time.sleep(60)"
    transport = spawn_stdio_transport(sys.executable, "-c", script, shutdown_timeout=0.1)
    reader, writer, process = await transport.__aenter__()
    closing = None
    try:
        assert (await asyncio.wait_for(reader.readline(), timeout=5)).strip() == b"ready"
        writer.write(b"x" * (1024 * 1024))
        assert writer.transport.get_write_buffer_size() > 0
        closing = asyncio.create_task(transport.__aexit__(None, None, None))
        await asyncio.wait_for(asyncio.shield(closing), timeout=5)
        assert process.returncode is not None
        if sys.platform != "win32":
            assert process.returncode == -(signal.SIGKILL if ignore_terminate else signal.SIGTERM)
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
        if closing is not None:
            await closing
        else:
            await transport.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_shutdown_flushes_stdin_before_eof() -> None:
    script = "import sys; data = sys.stdin.buffer.read(); print(len(data), flush=True)"
    async with spawn_stdio_transport(sys.executable, "-c", script) as (reader, writer, process):
        writer.write(b"x" * (1024 * 1024))
    assert process.returncode == 0
    assert (await reader.readline()).strip() == b"1048576"


@pytest.mark.asyncio
async def test_shutdown_preserves_body_exception() -> None:
    with pytest.raises(ValueError, match="body failure"):
        async with spawn_stdio_transport(sys.executable, "-c", "import sys; sys.stdin.buffer.read()") as (
            _reader,
            _writer,
            process,
        ):
            raise ValueError("body failure")
    assert process.returncode == 0


@pytest.mark.asyncio
async def test_shutdown_after_child_exit() -> None:
    async with spawn_stdio_transport(sys.executable, "-c", "pass") as (_reader, writer, process):
        await asyncio.wait_for(process.wait(), timeout=5)
        with contextlib.suppress(ConnectionError):
            await writer.drain()
    assert process.returncode == 0

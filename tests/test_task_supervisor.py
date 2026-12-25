import asyncio
import inspect

import pytest

from acp.task.supervisor import TaskSupervisor


async def _work() -> None:
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_closed_supervisor_closes_unstarted_coroutine() -> None:
    supervisor = TaskSupervisor(source="test")
    await supervisor.shutdown()
    coroutine = _work()

    try:
        with pytest.raises(RuntimeError, match="already closed"):
            supervisor.create(coroutine)
        assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
    finally:
        coroutine.close()


@pytest.mark.asyncio
async def test_closed_supervisor_leaves_borrowed_awaitables_alone() -> None:
    supervisor = TaskSupervisor(source="test")
    await supervisor.shutdown()
    future = asyncio.get_running_loop().create_future()
    coroutine = _work()
    coroutine.send(None)

    try:
        with pytest.raises(RuntimeError, match="already closed"):
            supervisor.create(future)
        assert not future.done()

        with pytest.raises(RuntimeError, match="already closed"):
            supervisor.create(coroutine)
        assert inspect.getcoroutinestate(coroutine) == inspect.CORO_SUSPENDED
    finally:
        future.cancel()
        coroutine.close()

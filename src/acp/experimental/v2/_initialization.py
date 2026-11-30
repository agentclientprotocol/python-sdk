from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from acp.exceptions import RequestError

from . import schema
from .meta import PROTOCOL_VERSION

InitializationPhase = Literal["uninitialized", "initializing", "initialized", "failed"]


def read_protocol_version(params: Any) -> int:
    if not isinstance(params, dict):
        raise RequestError.invalid_params({"details": "initialize params must be an object"})
    version = params.get("protocolVersion")
    if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version <= 0xFFFF:
        raise RequestError.invalid_params({"details": "initialize.protocolVersion must be an integer from 0 to 65535"})
    return version


class InitializationState:
    def __init__(self) -> None:
        self._phase: InitializationPhase = "uninitialized"
        self._failure: BaseException | None = None
        # Waiters retain the result of their attempt even if a retry has already started.
        self._ready: asyncio.Future[BaseException | None] | None = None
        self._lock = asyncio.Lock()
        self._locked = False
        self._initialized_once: bool = False

    @property
    def phase(self) -> InitializationPhase:
        return self._phase

    def begin(self, request: schema.InitializeRequest) -> None:
        if self._locked or self._phase in {"initializing", "failed"}:
            raise RequestError.invalid_request({"details": "ACP v2 connection cannot initialize at this point"})
        if request.protocol_version != PROTOCOL_VERSION:
            raise RequestError.invalid_params({
                "expectedProtocolVersion": PROTOCOL_VERSION,
                "receivedProtocolVersion": request.protocol_version,
            })
        self._start()

    def complete(self, response: schema.InitializeResponse) -> None:
        if self._phase != "initializing":
            raise RequestError.invalid_request({"details": "ACP v2 initialization is not in progress"})
        if response.protocol_version != PROTOCOL_VERSION:
            raise RequestError.invalid_request({
                "expectedProtocolVersion": PROTOCOL_VERSION,
                "receivedProtocolVersion": response.protocol_version,
            })
        self._initialized_once = True
        self._finish("initialized")

    def reject(self, error: BaseException) -> None:
        if self._initialized_once:
            self._finish("initialized")
        else:
            self._finish("uninitialized", error)

    def fail(self, error: BaseException) -> None:
        self._finish("failed", error)

    def _start(self) -> None:
        self._phase = "initializing"
        self._failure = None
        if self._ready is not None and self._ready.done():
            self._ready = None

    def _finish(self, phase: InitializationPhase, error: BaseException | None = None) -> None:
        self._phase = phase
        self._failure = error
        if self._ready is not None and not self._ready.done():
            self._ready.set_result(error)

    async def initialized(self) -> None:
        if self._phase in {"uninitialized", "initializing"} and self._failure is None:
            if self._ready is None:
                self._ready = asyncio.get_running_loop().create_future()
            error = await asyncio.shield(self._ready)
            if error is not None:
                raise error
            return
        if self._failure is not None:
            raise self._failure

    async def initialize_agent(
        self, params: Any, handle: Callable[[dict[str, Any]], Awaitable[schema.InitializeResponse]]
    ) -> schema.InitializeResponse:
        async with self._lock:
            if self._locked or self._phase == "failed":
                raise RequestError.invalid_request({
                    "details": "ACP v2 connection cannot initialize after another request"
                })
            requested = read_protocol_version(params)
            if requested < PROTOCOL_VERSION:
                raise RequestError.unsupported_protocol_version(requested, [PROTOCOL_VERSION])
            normalized = {**params, "protocolVersion": PROTOCOL_VERSION}

            self._start()
            try:
                response = await handle(normalized)
                self.complete(response)
            except BaseException as error:
                self.reject(error)
                raise
            return response

    async def require(self, method: str, *, lock: bool = False) -> None:
        while True:
            async with self._lock:
                if self._phase == "initialized":
                    if lock:
                        self._locked = True
                    return
                if self._phase != "initializing":
                    raise RequestError.invalid_request({
                        "details": f"ACP v2 connection must be initialized before {method!r}"
                    })
            await self.initialized()

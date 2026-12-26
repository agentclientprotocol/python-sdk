"""Protocol constants and JSON-RPC routing helpers for the HTTP/WS transport.

Ports the small helpers from #155's ``protocol.ts`` + ``jsonrpc.ts``: header
names, MIME types, endpoint path, and pure functions that classify JSON-RPC
messages and extract routing keys (``id`` normalization, ``sessionId``).
"""

from __future__ import annotations

import json
from typing import Any

from ..experimental.v2.meta import AGENT_METHODS as V2_AGENT_METHODS
from ..meta import AGENT_METHODS

__all__ = [
    "ACP_ENDPOINT_PATH",
    "CONNECTION_ID_HEADER",
    "CONTENT_TYPE_JSON",
    "CONTENT_TYPE_SSE",
    "INITIALIZE_METHOD",
    "LOAD_SESSION_METHOD",
    "RESUME_SESSION_METHOD",
    "SESSION_ATTACH_METHODS",
    "SESSION_ID_HEADER",
    "is_initialize_request",
    "is_response_message",
    "message_id_key",
    "method_requires_session_header",
    "session_id_from_message",
    "session_id_from_params",
    "session_id_from_result",
]

# Header names (case-insensitive on the wire; we normalize to these spellings).
CONNECTION_ID_HEADER = "Acp-Connection-Id"
SESSION_ID_HEADER = "Acp-Session-Id"
_DRAIN_HEADER = "Acp-Python-Session-Drain"

# MIME types.
CONTENT_TYPE_JSON = "application/json"
CONTENT_TYPE_SSE = "text/event-stream"

# Default endpoint path for the server and docs/examples.
ACP_ENDPOINT_PATH = "/acp"

INITIALIZE_METHOD = AGENT_METHODS["initialize"]
LOAD_SESSION_METHOD = AGENT_METHODS["session_load"]
RESUME_SESSION_METHOD = AGENT_METHODS["session_resume"]

# Methods that attach the ``sessionId`` given in their request. Their responses
# need not echo the ID, so both peers take it from the request.
SESSION_ATTACH_METHODS = frozenset({LOAD_SESSION_METHOD, RESUME_SESSION_METHOD})

# Agent methods whose params require ``sessionId`` in v1 or v2 and therefore
# require the ``Acp-Session-Id`` header on POST. ``session/options`` is
# excluded because its ``sessionId`` parameter is optional; ``session/new`` and
# ``session/list`` are connection-level.
_SESSION_SCOPED_METHODS = frozenset({
    AGENT_METHODS["session_archive"],
    AGENT_METHODS["session_cancel"],
    AGENT_METHODS["session_close"],
    AGENT_METHODS["session_delete"],
    AGENT_METHODS["session_fork"],
    AGENT_METHODS["session_load"],
    AGENT_METHODS["session_prompt"],
    AGENT_METHODS["session_resume"],
    AGENT_METHODS["session_set_config_option"],
    AGENT_METHODS["session_set_mode"],
    AGENT_METHODS["session_set_title"],
    AGENT_METHODS["session_status"],
    AGENT_METHODS["session_unarchive"],
    V2_AGENT_METHODS["session_rewind"],
    V2_AGENT_METHODS["terminal_cancel"],
    V2_AGENT_METHODS["tool_call_cancel"],
})


def is_initialize_request(message: dict[str, Any]) -> bool:
    """True if the message is an ``initialize`` JSON-RPC request."""
    return message.get("method") == INITIALIZE_METHOD and "id" in message


def is_response_message(message: dict[str, Any]) -> bool:
    """True if the message is a JSON-RPC response (has ``id`` and no ``method``)."""
    return "id" in message and "method" not in message


def _close_succeeded(message: dict[str, Any]) -> bool:
    error = message.get("error")
    return "result" in message or (isinstance(error, dict) and error.get("code") == -32002)


def method_requires_session_header(method: str | None) -> bool:
    """True if a POST for ``method`` must carry the ``Acp-Session-Id`` header."""
    return method in _SESSION_SCOPED_METHODS


def message_id_key(message_id: Any) -> str:
    """Encode a present JSON-RPC ``id`` as JSON to preserve its wire type."""
    return json.dumps(message_id)


def session_id_from_params(params: Any) -> str | None:
    """Extract ``sessionId`` from a request's ``params`` object, if present."""
    if isinstance(params, dict):
        session_id = params.get("sessionId")
        if isinstance(session_id, str):
            return session_id
    return None


def session_id_from_result(result: Any) -> str | None:
    """Extract ``sessionId`` from a response's ``result`` object, if present."""
    if isinstance(result, dict):
        session_id = result.get("sessionId")
        if isinstance(session_id, str):
            return session_id
    return None


def session_id_from_message(message: dict[str, Any]) -> str | None:
    """Extract a ``sessionId`` from either a request's params or a response's result."""
    return session_id_from_params(message.get("params")) or session_id_from_result(message.get("result"))

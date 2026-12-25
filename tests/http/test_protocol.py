"""Schema-driven and unit tests for HTTP/WS protocol routing helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from acp.http.protocol import method_requires_session_header

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "schema_path",
    [
        REPO_ROOT / "schema" / "schema.json",
        REPO_ROOT / "schema" / "v2" / "schema.json",
    ],
    ids=["v1", "v2"],
)
def test_method_requires_session_header_matches_schema_required_session_id(schema_path: Path) -> None:
    """Every Agent request/notification whose params require sessionId requires Acp-Session-Id."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for name, definition in schema["$defs"].items():
        method = definition.get("x-method")
        if definition.get("x-side") != "agent" or not method or name.endswith("Response"):
            continue
        requires_session_id = "sessionId" in definition.get("required", [])
        assert method_requires_session_header(method) is requires_session_id, f"{schema_path.name}: {method} ({name})"

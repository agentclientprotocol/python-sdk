"""Regression tests for the schema-v1.18 "custom or future" catch-all union idiom.

These guard the codegen support in ``scripts/gen_schema.py``: unknown discriminator
values must resolve to the catch-all variant while preserving the raw payload, and
known values must still resolve to their specific typed variant.
"""

import asyncio
from typing import cast, get_type_hints

import pytest
from pydantic import TypeAdapter, ValidationError

from acp import Client, connect_to_agent
from acp.agent.connection import AgentSideConnection
from acp.connection import Connection
from acp.exceptions import RequestError
from acp.schema import (
    AcceptElicitationResponse,
    CreateElicitationRequest,
    CreateElicitationResponse,
    CreateOtherElicitationRequest,
    ElicitationFormSessionMode,
    ElicitationOtherPropertySchema,
    ElicitationSchema,
    ElicitationStringPropertySchema,
    OtherElicitationResponse,
    OtherMultiSelectItems,
    StringMultiSelectItems,
    TitledMultiSelectItems,
)

_RESPONSE = TypeAdapter(CreateElicitationResponse)
_REQUEST = TypeAdapter(CreateElicitationRequest)


def test_known_elicitation_response_resolves_to_specific_variant() -> None:
    assert isinstance(_RESPONSE.validate_python({"action": "accept"}), AcceptElicitationResponse)


def test_custom_elicitation_response_falls_back_to_catchall() -> None:
    parsed = _RESPONSE.validate_python({"action": "x-snooze", "until": "later"})
    assert isinstance(parsed, OtherElicitationResponse)
    assert parsed.action == "x-snooze"
    assert parsed.model_dump(by_alias=True)["until"] == "later"


def test_elicitation_return_annotation_matches_client() -> None:
    client_return = get_type_hints(Client.create_elicitation)["return"]
    assert client_return == CreateElicitationResponse
    assert get_type_hints(AgentSideConnection.create_elicitation)["return"] == client_return


@pytest.mark.asyncio
async def test_custom_elicitation_response_roundtrip(connect, client, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = OtherElicitationResponse.model_validate({"action": "x-snooze", "until": "later"})

    async def create_elicitation(**kwargs) -> OtherElicitationResponse:
        return expected

    monkeypatch.setattr(client, "create_elicitation", create_elicitation)
    agent_conn, client_conn = connect(use_unstable_protocol=True)
    async with agent_conn, client_conn:
        response = await agent_conn.create_elicitation(
            "Need input",
            ElicitationFormSessionMode(session_id="sess", requested_schema=ElicitationSchema(properties={})),
        )

    assert isinstance(response, OtherElicitationResponse)
    assert response == expected


def test_malformed_known_variant_is_rejected_not_catchall() -> None:
    # A "form" request missing the required requestedSchema must fail validation rather
    # than silently degrade to the catch-all (restores the schema's dropped `not` clause).
    with pytest.raises(ValidationError):
        _REQUEST.validate_python({"mode": "form", "message": "hi", "sessionId": "s1"})


def test_custom_elicitation_request_preserves_mode_and_payload() -> None:
    parsed = _REQUEST.validate_python({
        "mode": "x-voice",
        "message": "speak now",
        "sessionId": "sess-1",
        "codec": "opus",
    })
    assert isinstance(parsed, CreateOtherElicitationRequest)
    assert parsed.mode == "x-voice"
    assert parsed.model_dump(by_alias=True)["codec"] == "opus"


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_custom_elicitation_mode_dispatches_over_the_wire(server, legacy: bool) -> None:
    class ModernClient(Client):
        async def create_elicitation(self, **kwargs):
            pytest.fail("Unsupported modes must fail before invoking the handler")

    class LegacyClient:
        def on_connect(self, conn):
            pass

        async def createElicitation(self, params):
            assert isinstance(params, CreateOtherElicitationRequest)
            assert params.mode == "x-voice"
            return {"action": "decline"}

    async def handler(method, params, is_notification):
        pytest.fail(f"Unexpected incoming method: {method}")

    async with (
        connect_to_agent(
            cast(Client, LegacyClient()) if legacy else ModernClient(),
            server.client_writer,
            server.client_reader,
            use_unstable_protocol=True,
        ),
        Connection(handler, server.server_writer, server.server_reader) as peer,
    ):
        payload = {"mode": "x-voice", "message": "hi", "sessionId": "s"}
        request = peer.send_request("elicitation/create", payload)
        if legacy:
            with pytest.warns(DeprecationWarning):
                assert await asyncio.wait_for(request, timeout=1) == {"action": "decline"}
        else:
            with pytest.raises(RequestError, check=lambda error: error.code == -32602):
                await asyncio.wait_for(request, timeout=1)


def test_elicitation_property_schema_catchall() -> None:
    adapter = TypeAdapter(ElicitationStringPropertySchema | ElicitationOtherPropertySchema)
    assert isinstance(adapter.validate_python({"type": "string"}), ElicitationStringPropertySchema)
    custom = adapter.validate_python({"type": "x-slider", "min": 0, "max": 9})
    assert isinstance(custom, ElicitationOtherPropertySchema)
    assert custom.model_dump(by_alias=True)["max"] == 9


def test_multi_select_items_variants() -> None:
    adapter = TypeAdapter(StringMultiSelectItems | OtherMultiSelectItems | TitledMultiSelectItems)
    assert isinstance(adapter.validate_python({"type": "string", "enum": ["a", "b"]}), StringMultiSelectItems)
    assert isinstance(adapter.validate_python({"anyOf": [{"const": "a", "title": "A"}]}), TitledMultiSelectItems)
    assert isinstance(adapter.validate_python({"type": "x-chips", "note": "hi"}), OtherMultiSelectItems)

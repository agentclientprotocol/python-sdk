from __future__ import annotations

import pytest

from acp.contrib.session_state import SessionAccumulator
from acp.contrib.tool_calls import ToolCallTracker
from acp.schema import ContentToolCallContent, SessionNotification, TextContentBlock, ToolCallLocation, ToolCallProgress


def test_tool_call_tracker_generates_ids_and_updates():
    tracker = ToolCallTracker(id_factory=lambda: "generated-id")
    start = tracker.start("external", title="Run command", name="shell")
    assert start.tool_call_id == "generated-id"
    assert start.name == "shell"
    progress = tracker.progress("external", name="terminal", status="completed")
    assert isinstance(progress, ToolCallProgress)
    assert progress.tool_call_id == "generated-id"
    assert progress.name == "terminal"
    view = tracker.view("external")
    assert view.name == "terminal"
    assert view.status == "completed"


def test_tool_call_tracker_keeps_name_on_null_update() -> None:
    tracker = ToolCallTracker()
    tracker.start("external", title="Read file", name="read_file")

    progress = tracker.progress("external", name=None, title="Read README")

    assert progress.name is None
    assert tracker.view("external").title == "Read README"
    assert tracker.view("external").name == "read_file"
    assert tracker.tool_call_model("external").name == "read_file"


def test_tool_call_tracker_streaming_text_updates_content():
    tracker = ToolCallTracker(id_factory=lambda: "stream-id")
    tracker.start("external", title="Stream", status="in_progress")
    update1 = tracker.append_stream_text("external", "hello")
    assert update1.content is not None
    first_content = update1.content[0]
    assert isinstance(first_content, ContentToolCallContent)
    assert isinstance(first_content.content, TextContentBlock)
    assert first_content.content.text == "hello"
    update2 = tracker.append_stream_text("external", ", world", status="in_progress")
    assert update2.content is not None
    second_content = update2.content[0]
    assert isinstance(second_content, ContentToolCallContent)
    assert isinstance(second_content.content, TextContentBlock)
    assert second_content.content.text == "hello, world"


@pytest.mark.parametrize("field", ["raw_input", "raw_output"])
def test_tracker_start_snapshots_incoming_raw_payloads(field: str) -> None:
    tracker = ToolCallTracker()
    payload = {"nested": ["original"]}
    notification = tracker.start(
        "external",
        title="Run",
        raw_input=payload if field == "raw_input" else None,
        raw_output=payload if field == "raw_output" else None,
    )

    payload["nested"].append("caller mutation")

    assert getattr(tracker.view("external"), field) == {"nested": ["original"]}
    assert getattr(notification, field) == {"nested": ["original"]}


@pytest.mark.parametrize("field", ["raw_input", "raw_output"])
def test_tracker_progress_snapshots_and_isolates_raw_payloads(field: str) -> None:
    tracker = ToolCallTracker()
    tracker.start("external", title="Run")
    payload = {"nested": ["updated"]}

    progress = tracker.progress(
        "external",
        raw_input=payload if field == "raw_input" else None,
        raw_output=payload if field == "raw_output" else None,
    )

    payload["nested"].append("caller mutation")
    assert getattr(progress, field) == {"nested": ["updated"]}
    assert getattr(tracker.view("external"), field) == {"nested": ["updated"]}

    getattr(progress, field)["nested"].append("returned mutation")
    assert getattr(tracker.view("external"), field) == {"nested": ["updated"]}


@pytest.mark.parametrize("field", ["raw_input", "raw_output"])
def test_tracker_isolates_returned_raw_payloads_across_views_and_models(field: str) -> None:
    tracker = ToolCallTracker()
    payload = {"nested": ["original"]}
    start = tracker.start(
        "external",
        title="Run",
        raw_input=payload if field == "raw_input" else None,
        raw_output=payload if field == "raw_output" else None,
    )

    getattr(start, field)["nested"].append("start mutation")
    assert getattr(tracker.view("external"), field) == {"nested": ["original"]}

    view = tracker.view("external")
    getattr(view, field)["nested"].append("view mutation")
    assert getattr(tracker.view("external"), field) == {"nested": ["original"]}

    model = tracker.tool_call_model("external")
    getattr(model, field)["nested"].append("model mutation")
    assert getattr(tracker.view("external"), field) == {"nested": ["original"]}


@pytest.mark.parametrize("payload", [None, False, 0, "text", ["item"]])
def test_tracker_preserves_json_raw_payload_values(payload: object) -> None:
    tracker = ToolCallTracker()
    tracker.start("external", title="Run", raw_input=payload, raw_output=payload)

    assert tracker.view("external").raw_input == payload
    assert tracker.tool_call_model("external").raw_output == payload


def test_tracker_progress_can_clear_raw_payloads() -> None:
    tracker = ToolCallTracker()
    tracker.start("external", title="Run", raw_input={"old": True}, raw_output={"old": True})

    progress = tracker.progress("external", raw_input=None, raw_output=None)

    assert progress.raw_input is None
    assert progress.raw_output is None
    assert tracker.view("external").raw_input is None
    assert tracker.view("external").raw_output is None


def test_tracker_and_snapshot_distinguish_cleared_tool_collections_from_omitted() -> None:
    tracker = ToolCallTracker(id_factory=lambda: "call")
    accumulator = SessionAccumulator()

    start = tracker.start("external", title="Read file")
    snapshot = accumulator.apply(SessionNotification(session_id="s", update=start))
    for view in (tracker.view("external"), snapshot.tool_calls["call"]):
        assert view.content is None
        assert view.locations is None

    populated = tracker.progress(
        "external",
        content=[ContentToolCallContent(content=TextContentBlock(text="Working"))],
        locations=[ToolCallLocation(path="/workspace/input.txt")],
    )
    before = accumulator.apply(SessionNotification(session_id="s", update=populated))
    cleared = tracker.progress("external", content=[], locations=[])
    accumulator.apply(SessionNotification(session_id="s", update=cleared))
    done = tracker.progress("external", status="completed")
    after = accumulator.apply(SessionNotification(session_id="s", update=done))

    assert before.tool_calls["call"].content
    assert before.tool_calls["call"].locations
    for view in (tracker.view("external"), after.tool_calls["call"]):
        assert view.content == ()
        assert view.locations == ()

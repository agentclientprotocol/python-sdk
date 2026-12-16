# Contrib Utilities

> **Experimental.** Modules under `acp.contrib` package opt-in stateful helpers for common client and agent workflows. Their APIs may evolve across releases.

Both the tracker view and the session snapshot distinguish tool collections that have not been supplied (`None`) from `content` or `locations` explicitly cleared with an empty list (`()`).

## Available helpers

- **`acp.contrib.session_state.SessionAccumulator`** — aggregates incoming `SessionNotification` updates into immutable `SessionSnapshot` models for UI rendering.
- **`acp.contrib.tool_calls.ToolCallTracker`** — tracks active tool call lifecycles and emits canonical `ToolCallStart` / `ToolCallProgress` updates.
- **`acp.contrib.permissions.PermissionBroker`** — coordinates `request_permission` prompts using tracked tool call state and default approve/reject options.

## `SessionAccumulator` (`acp.contrib.session_state`)

Feed raw `SessionNotification` events into one accumulator per active session and render from immutable snapshots:

- `apply(notification)` merges message chunks, plan updates, mode/config changes, and `tool_call` / `tool_call_update` payloads (including out-of-order updates).
- `snapshot()` returns an immutable `SessionSnapshot` Pydantic model with copied tool input/output payloads.
- Each tool call snapshot includes the optional programmatic `name`. An update that omits the name or sets it to `null` leaves the previous name unchanged.
- `subscribe(callback)` pushes updated snapshots to subscribers whenever state changes.
- `auto_reset_on_session_change` resets accumulated state automatically when a new `session_id` arrives.

### Keep interleaved sessions separate

By default, switching session IDs resets the accumulator. Setting
`auto_reset_on_session_change=False` rejects a different ID instead of retaining
both sessions. If one client displays multiple sessions, route each notification
by session ID before applying it:

```python
from collections import defaultdict

from acp.contrib import SessionAccumulator
from acp.schema import SessionNotification, ToolCallProgress, ToolCallStart

sessions = defaultdict(SessionAccumulator)


def receive(event: SessionNotification) -> None:
    sessions[event.session_id].apply(event)


# The same tool call ID can appear in different sessions.
for session_id, title in [("a", "Read README"), ("b", "List files")]:
    receive(
        SessionNotification(
            session_id=session_id,
            update=ToolCallStart(tool_call_id="1", title=title, status="in_progress"),
        )
    )

receive(
    SessionNotification(
        session_id="a",
        update=ToolCallProgress(tool_call_id="1", status="completed"),
    )
)

first = sessions["a"].snapshot().tool_calls["1"]
second = sessions["b"].snapshot().tool_calls["1"]
assert (first.title, first.status) == ("Read README", "completed")
assert (second.title, second.status) == ("List files", "in_progress")
```

Keep this mapping local to the connection. When a session closes, remove its
entry with `sessions.pop(session_id, None)` to release its accumulated history.

## `ToolCallTracker` and `PermissionBroker` (`acp.contrib.tool_calls`, `acp.contrib.permissions`)

Share a single `ToolCallTracker` with `PermissionBroker` in your agent loop to keep tool updates and permission requests synchronized:

- `ToolCallTracker.start()`, `progress()`, and `append_stream_text()` emit `ToolCallStart` and `ToolCallProgress` updates while maintaining an in-memory view via `view()` and `tool_call_model()`.
- Omitting `name` or passing `name=None` to `progress()` preserves the current tool name in the tracker and subsequent permission requests.
- `PermissionBroker.request_for()` builds and sends `request_permission` calls using tracked tool call state (or an explicit `ToolCall`) and optional extra content blocks.
- `default_permission_options()` provides the standard **Approve**, **Approve for session**, and **Reject** option triple. Omitting `options` or passing `None` applies the broker's defaults; passing an empty list raises `MissingPermissionOptionsError` before sending the request.

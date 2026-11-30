<a href="https://agentclientprotocol.com/">
  <img alt="Agent Client Protocol" src="https://zed.dev/img/acp/banner-dark.webp">
</a>

# Agent Client Protocol SDK (Python)

Build [Agent Client Protocol (ACP)](https://agentclientprotocol.com/) agents and clients in Python with generated Pydantic models and asyncio transports over stdio, Streamable HTTP, and WebSocket.

> **ACP v2 is available in Preview:** "Preview is the same stage our RFDs go through before we complete them. The work is implemented and ready for broad review. For v2, that means we think the design is settled enough to build on. If you were waiting for the Draft to stop moving before you started, this is the time to start." — [ACP v2 is available in Preview](https://agentclientprotocol.com/announcements/acp-v2-preview)

```bash
pip install agent-client-protocol
# Optional remote transports:
pip install "agent-client-protocol[http]"
```

## Guides

- **[Quickstart](quickstart.md)** — Connect an agent to an ACP client, spawn agents from Python, and stream messages and tool calls.
- **[Protocol Features (v1)](protocol-features.md)** — Enable unstable methods, stream session notices, bridge stateless MCP-over-ACP, cancel requests, and add extensions.
- **[Web Transport](web-transport.md)** — Run ACP over Streamable HTTP and WebSocket with Starlette.
- **[Protocol v2 (Preview)](experimental-v2.md)** — Build on the v2 preview runtime and serve v1/v2 together with `AgentProtocolRouter`.
- **[Contrib Utilities](contrib.md)** — Reuse stateful helpers for session snapshots, tool call tracking, and permission prompts.

## Reference & Project

- **[API Reference](api-reference.md)** — Signatures and docstrings for the primary SDK entrypoints.
- **[Migration Guides](migration-guide-1.x.md)** — Upgrade notes for 1.x and earlier releases.
- **[Use Cases](use-cases.md)** · **[Testing & Conformance](testing.md)** · **[Releasing](releasing.md)**

Questions and feedback are welcome in [GitHub Discussions](https://github.com/agentclientprotocol/python-sdk/discussions) and on [Zulip](https://agentclientprotocol.zulipchat.com/).

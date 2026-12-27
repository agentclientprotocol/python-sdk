# Contributing

Thanks for helping improve the Agent Client Protocol Python SDK! This guide mirrors the concise tone of the README/index so you can skim it quickly and get back to building.

## Where your help matters most

We welcome thoughtful, accountable contributions—whether written by hand or with AI assistance. Because maintainer review attention is our scarcest resource, we prioritize issues and pull requests grounded in real usage rather than speculative code scanning.

The highest-value contributions typically come from three sources:

1. **Established patterns from other ACP SDKs** — aligning with proven behavior in the TypeScript, Rust, or Java ACP SDKs, or closing concrete gaps against the upstream ACP specification and TCK.
2. **Mature idioms from peer Python protocol SDKs** — bringing battle-tested Python runtime conventions (for example, from the MCP Python SDK) for stdio, HTTP/WebSocket, or asyncio lifecycle handling.
3. **Real downstream problems** — fixes and designs worked backwards from an actual agent, client, or cross-SDK integration you run, rather than hypothetical edge cases constructed from reading source code.

### Triage expectations and AI-assisted contributions

AI tools are welcome as an aid, with a human contributor taking full ownership of accuracy, design fit, and follow-through. Please avoid using agents to scan the repository to file issues or open PRs for defensive hardening, synthetic edge cases, hot-path copies, or unstandardized protocol extensions.

To keep maintainer bandwidth focused on grounded work, **issues and pull requests that look technically valid in isolation but lack a clear real-world use case—or introduce speculative complexity outside the protocol—may be closed without feedback.** If you are unsure whether a finding is worth tracking or building, please start in Discussions first so we can align before filing an issue or opening a PR.

## Ways to help

- **Report bugs** — file an issue with repro steps, OS + Python versions, and any environment toggles.
- **Improve docs/examples** — clarify workflows, add integration notes, or document a new transport.
- **Fix issues** — search for `bug` / `help wanted` labels or tackle anything that affects your integration.
- **Propose features** — describe the use case, API shape, and constraints so we can scope the work together.

## Filing great issues

When reporting a bug or requesting a feature, include:

- The ACP schema / SDK version you’re using.
- How to reproduce the behaviour (commands, inputs, expected vs. actual).
- Logs or payload snippets when available (scrub secrets).

## Local workflow

1. **Fork & clone** your GitHub fork: `git clone git@github.com:<you>/python-sdk.git`.
2. **Bootstrap tooling** inside the repo root: `make install`. This provisions `uv`, syncs deps, and installs pre-commit hooks.
3. **Create a topic branch:** `git checkout -b feat-my-improvement`.
4. **Develop + document:**
   - Keep code typed (Python 3.10+), prefer generated models/helpers over dicts.
   - Update docs/examples when user-facing behaviour shifts.
5. **Run the test gauntlet:**
   ```bash
   make check   # formatting, lint, type analysis, deps
   make test    # pytest + doctests
   ```
   Optional: `ACP_ENABLE_GEMINI_TESTS=1 make test` when you have the Gemini CLI available.
6. **(Optional) Cross-Python smoke:** Run `uv run --python 3.11 tox` to test across Python versions, including 3.10.
7. **Commit + push:** `git commit -m "feat: add better tool call helper"` followed by `git push origin <branch>`.

## Pull request checklist

- [ ] PR title follows Conventional Commits.
- [ ] Tests cover the new behaviour (or the reason they’re not needed is documented).
- [ ] `make check` / `make test` output is attached or referenced.
- [ ] Docs and examples reflect user-visible changes.
- [ ] Any schema regeneration (`make gen-all`) is called out explicitly.

## Need help?

Open a discussion or ping us in the ACP Zulip if you’re stuck on design decisions, transport quirks, or schema questions. We’d rather collaborate early than rework later.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { Readable, Writable } from "node:stream";
import { randomUUID } from "node:crypto";

import * as v1 from "@agentclientprotocol/sdk";
import * as v2 from "@agentclientprotocol/sdk/experimental/v2";

const info = { name: "nightly-typescript", version: "1.0.0" };
const text = (value) => ({ type: "text", text: value });
const echoMethod = "_vendor/echo";
const noteMethod = "_vendor/note";

function stream(sdk, reader, writer) {
  return sdk.ndJsonStream(Writable.toWeb(writer), Readable.toWeb(reader));
}

async function runClient(version, downgrade, command) {
  const sdk = version === 1 ? v1 : v2;
  const child = spawn(command[0], command.slice(1), { stdio: ["pipe", "pipe", "inherit"] });
  const exited = once(child, "close");
  const updates = [];
  const events = new Map();
  let permissionRequests = 0;
  const app = sdk.client()
    .onNotification("session/update", ({ params }) => {
      updates.push(params);
      const key = params.update.stopReason ?? params.update.state;
      events.get(key)?.();
    })
    .onRequest("session/request_permission", ({ params }) => {
      permissionRequests++;
      assert.equal(params.options[0].kind, "allow_once");
      return { outcome: { outcome: "selected", optionId: params.options[0].optionId } };
    });
  const nextState = (key) => new Promise((resolve) => events.set(key, resolve));

  try {
    await app.connectWith(stream(sdk, child.stdout, child.stdin), async (agent) => {
      // The v2 client requires a v2 result. For downgrade, ask for v2 with
      // the v1 client, then continue on that connection with v1 methods.
      const initialize = version === 2 || downgrade
        ? { protocolVersion: 2, info }
        : { protocolVersion: 1, clientInfo: info };
      assert.equal((await agent.request("initialize", initialize)).protocolVersion, version);
      const { sessionId } = await agent.request("session/new", { cwd: process.cwd(), mcpServers: [] });

      await agent.notify(noteMethod, { value: "typescript" });
      assert.deepEqual(await agent.request(echoMethod, { check: 1 }), {
        echo: { check: 1 }, note: { value: "typescript" },
      });

      if (version === 1) {
        const result = await agent.request("session/prompt", { sessionId, prompt: [text("check permission")] });
        assert.equal(result.stopReason, "end_turn");
        assert.equal(permissionRequests, 1);
        assert.ok(updates.some(({ update }) => update.content?.text === "permission granted"));
      } else {
        const idle = nextState("end_turn");
        const { messageId } = await agent.request("session/prompt", { sessionId, prompt: [text("typescript echo")] });
        assert.ok(messageId);
        await idle;
        assert.ok(updates.some(({ update }) => update.sessionUpdate === "user_message" && update.messageId === messageId));
        assert.ok(updates.some(({ update }) => update.content?.text === "typescript echo"));
        const running = nextState("running");
        const cancelled = nextState("cancelled");
        const waiting = await agent.request("session/prompt", { sessionId, prompt: [text("wait_for_cancel")] });
        assert.ok(waiting.messageId && waiting.messageId !== messageId);
        await running;
        await agent.notify("session/cancel", { sessionId });
        await cancelled;
      }
      assert.ok(updates.every((update) => update.sessionId === sessionId));
    });
  } finally {
    child.stdin.end();
    assert.deepEqual(await exited, [0, null], "recorded agent must exit successfully at EOF");
  }
}

function runAgent(version) {
  const sdk = version === 1 ? v1 : v2;
  const sessions = new Set();
  let note;
  const app = sdk.agent()
    .onRequest("initialize", () => version === 1
      ? { protocolVersion: 1, agentInfo: info }
      : { protocolVersion: 2, info, capabilities: { session: {} } })
    .onRequest("session/new", () => {
      const sessionId = randomUUID();
      sessions.add(sessionId);
      return { sessionId };
    })
    .onNotification(noteMethod, (value) => value, ({ params }) => { note = params; })
    .onRequest(echoMethod, (value) => value, ({ params }) => ({ echo: params, note }))
    .onRequest("session/prompt", async ({ params, client }) => {
      const { sessionId, prompt } = params;
      assert.ok(sessions.has(sessionId));
      const update = (value) => client.notify("session/update", { sessionId, update: value });
      const content = prompt[0];
      if (version === 1) {
        const option = { optionId: "allow", name: "Allow", kind: "allow_once" };
        const toolCall = { toolCallId: "permission-check", title: "Permission check" };
        await update({ sessionUpdate: "tool_call", ...toolCall });
        const { outcome } = await client.request("session/request_permission", { sessionId, toolCall, options: [option] });
        assert.equal(outcome.optionId, option.optionId);
        await update({ sessionUpdate: "agent_message_chunk", content });
        return { stopReason: "end_turn" };
      }

      const messageId = randomUUID();
      await update({ sessionUpdate: "user_message", messageId, content: prompt });
      await update({ sessionUpdate: "state_update", state: "running" });
      await update({ sessionUpdate: "agent_message_chunk", messageId: randomUUID(), content });
      await update({ sessionUpdate: "state_update", state: "idle", stopReason: "end_turn" });
      return { messageId };
    });
  return app.connect(stream(sdk, process.stdin, process.stdout)).closed;
}

const [role, version, ...args] = process.argv.slice(2);
if (role === "client") {
  const [mode, ...command] = args;
  await runClient(Number(version), mode === "downgrade", command);
} else {
  assert.equal(role, "agent");
  await runAgent(Number(version));
}

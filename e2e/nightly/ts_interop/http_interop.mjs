import assert from "node:assert/strict";
import { createServer } from "node:http";
import { WebSocketServer } from "ws";

import * as acp from "@agentclientprotocol/sdk/unstable";
import * as acpV2 from "@agentclientprotocol/sdk/experimental/v2/unstable";
import { createHttpStream } from "@agentclientprotocol/sdk/experimental/http-client";
import { createWebSocketStream } from "@agentclientprotocol/sdk/experimental/ws-client";
import { AcpServer } from "@agentclientprotocol/sdk/experimental/server";
import {
  createNodeHttpHandler,
  createNodeWebSocketUpgradeHandler,
} from "@agentclientprotocol/sdk/experimental/node";

const BIG_UPDATE_BYTES = 1_200_000;

async function serveApp(app) {
  const server = new AcpServer({ agent: app });
  const httpHandler = createNodeHttpHandler(server);
  const wss = new WebSocketServer({ noServer: true, maxPayload: 16 * 1024 * 1024 });
  const wsUpgrade = createNodeWebSocketUpgradeHandler(server, wss);

  const httpServer = createServer((req, res) => httpHandler(req, res));
  httpServer.on("upgrade", (req, socket, head) => wsUpgrade(req, socket, head));

  await new Promise((resolve) => httpServer.listen(0, "127.0.0.1", resolve));
  const { port } = httpServer.address();
  console.log(JSON.stringify({ port }));

  const shutdown = async () => {
    await server.close();
    httpServer.close(() => process.exit(0));
  };
  process.once("SIGTERM", shutdown);
  process.once("SIGINT", shutdown);
}

async function startV1Server() {
  const durableSessions = new Map();
  let seq = 0;

  const app = acp
    .agent()
    .onRequest("initialize", () => ({
      protocolVersion: acp.PROTOCOL_VERSION,
      agentCapabilities: {
        loadSession: true,
        sessionCapabilities: { fork: {}, title: {}, resume: {} },
      },
    }))
    .onRequest("session/new", ({ params }) => {
      const sessionId = `ts-sess-${++seq}`;
      durableSessions.set(sessionId, { cwd: params.cwd, history: [], title: null });
      return { sessionId };
    })
    .onRequest("session/set_title", ({ params }) => {
      const session = durableSessions.get(params.sessionId);
      assert.ok(session, `unknown session ${params.sessionId}`);
      session.title = params.title;
      return { title: params.title };
    })
    .onRequest("session/fork", ({ params }) => {
      assert.ok(durableSessions.has(params.sessionId), `unknown session ${params.sessionId}`);
      const forkedId = `${params.sessionId}-fork-${++seq}`;
      durableSessions.set(forkedId, { cwd: params.cwd, history: [], title: null });
      return { sessionId: forkedId };
    })
    .onRequest("session/load", async ({ params, client }) => {
      const session = durableSessions.get(params.sessionId);
      assert.ok(session, `unknown persisted session ${params.sessionId}`);
      for (const update of session.history) {
        await client.notify("session/update", { sessionId: params.sessionId, update });
      }
      return {};
    })
    .onRequest("session/resume", ({ params }) => {
      assert.ok(durableSessions.has(params.sessionId), `unknown session ${params.sessionId}`);
      return {};
    })
    .onRequest("session/prompt", async ({ params, client }) => {
      const session = durableSessions.get(params.sessionId);
      assert.ok(session, `unknown session ${params.sessionId}`);
      const text = params.prompt?.[0]?.text ?? "";
      if (text === "big") {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "B".repeat(BIG_UPDATE_BYTES) },
          },
        });
        return { stopReason: "end_turn" };
      }
      const perm = await client.request("session/request_permission", {
        sessionId: params.sessionId,
        toolCall: { toolCallId: "tc-1", title: "Confirm from TS" },
        options: [{ optionId: "allow", name: "Allow", kind: "allow_once" }],
      });
      assert.equal(perm.outcome.outcome, "selected");
      const update = {
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: `ts-echo:${text}` },
      };
      session.history.push(update);
      await client.notify("session/update", { sessionId: params.sessionId, update });
      return { stopReason: "end_turn" };
    });

  await serveApp(app);
}

async function startV2Server() {
  const durableSessions = new Map();
  let seq = 0;

  const app = acpV2
    .agent()
    .onRequest("initialize", () => ({
      protocolVersion: 2,
      info: { name: "ts-v2-http-server", version: "1.0.0" },
      capabilities: { session: {}, quota: {} },
    }))
    .onRequest("quota/status", () => ({
      pools: [{ poolId: "plan", state: "available", meters: [{ meterId: "5h", usedPercent: 10 }] }],
    }))
    .onRequest("session/new", ({ params }) => {
      const sessionId = `ts-v2-sess-${++seq}`;
      durableSessions.set(sessionId, { cwd: params.cwd });
      return { sessionId };
    })
    .onRequest("session/resume", ({ params }) => {
      assert.ok(durableSessions.has(params.sessionId), `unknown v2 session ${params.sessionId}`);
      return {};
    })
    .onRequest("session/rewind", async ({ params, client }) => {
      assert.ok(durableSessions.has(params.sessionId), `unknown v2 session ${params.sessionId}`);
      await client.notify("session/update", {
        sessionId: params.sessionId,
        update: { sessionUpdate: "session_rewound", cursorId: params.cursorId },
      });
      return {};
    });

  await serveApp(app);
}

async function runV1Client(transport, url) {
  const mkStream = () => (transport === "http" ? createHttpStream(url) : createWebSocketStream(url));

  const updates = [];
  let permissions = 0;
  const app = acp
    .client()
    .onNotification("session/update", ({ params }) => {
      updates.push(params);
    })
    .onRequest("session/request_permission", ({ params }) => {
      permissions++;
      return { outcome: { outcome: "selected", optionId: params.options[0].optionId } };
    });

  let savedSessionId;
  await app.connectWith(mkStream(), async (agent) => {
    const init = await agent.request("initialize", { protocolVersion: 1 });
    assert.equal(init.protocolVersion, 1);

    const { sessionId } = await agent.request("session/new", { cwd: process.cwd(), mcpServers: [] });
    savedSessionId = sessionId;

    const titleRes = await agent.request("session/set_title", { sessionId, title: "From TS" });
    assert.equal(titleRes.title, "From TS");

    const forked = await agent.request("session/fork", { sessionId, cwd: process.cwd() });
    assert.ok(forked.sessionId && forked.sessionId !== sessionId);

    const reply = await agent.request("session/prompt", {
      sessionId,
      prompt: [{ type: "text", text: "hello-py" }],
    });
    assert.equal(reply.stopReason, "end_turn");
    assert.equal(permissions, 1);
    assert.ok(updates.some((u) => u.sessionId === sessionId && u.update.content?.text === "py-echo:hello-py"));

    if (transport === "ws") {
      const bigReply = await agent.request("session/prompt", {
        sessionId,
        prompt: [{ type: "text", text: "big" }],
      });
      assert.equal(bigReply.stopReason, "end_turn");
      assert.ok(updates.some((u) => u.update.content?.text?.length === BIG_UPDATE_BYTES));
    }
  });

  // Fresh connection: exercise persisted session/load (pre-opened SSE + Acp-Session-Id POST).
  const replayUpdates = [];
  const app2 = acp.client().onNotification("session/update", ({ params }) => {
    replayUpdates.push(params);
  });
  await app2.connectWith(mkStream(), async (agent) => {
    await agent.request("initialize", { protocolVersion: 1 });
    await agent.request("session/load", { sessionId: savedSessionId, cwd: process.cwd(), mcpServers: [] });
    assert.ok(
      replayUpdates.some((u) => u.sessionId === savedSessionId && u.update.content?.text === "py-echo:hello-py"),
      `expected replayed update, got ${JSON.stringify(replayUpdates)}`,
    );
  });
}

async function runV2Client(transport, url) {
  const mkStream = () => (transport === "http" ? createHttpStream(url) : createWebSocketStream(url));
  const updates = [];
  const app = acpV2.client().onNotification("session/update", ({ params }) => {
    updates.push(params);
  });

  let savedSessionId;
  await app.connectWith(mkStream(), async (agent) => {
    const init = await agent.request("initialize", {
      protocolVersion: 2,
      info: { name: "ts-v2-http-client", version: "1.0.0" },
    });
    assert.equal(init.protocolVersion, 2);

    const quota = await agent.request("quota/status", {});
    assert.equal(quota.pools[0].poolId, "plan");

    const { sessionId } = await agent.request("session/new", { cwd: process.cwd() });
    savedSessionId = sessionId;

    await agent.request("session/rewind", { sessionId, cursorId: "cur-1" });
    assert.ok(
      updates.some(
        (u) =>
          u.sessionId === sessionId &&
          u.update.sessionUpdate === "session_rewound" &&
          u.update.cursorId === "cur-1",
      ),
    );
  });

  const app2 = acpV2.client();
  await app2.connectWith(mkStream(), async (agent) => {
    await agent.request("initialize", {
      protocolVersion: 2,
      info: { name: "ts-v2-http-client", version: "1.0.0" },
    });
    await agent.request("session/resume", { sessionId: savedSessionId, cwd: process.cwd() });
  });
}

const [mode, version, transport, url] = process.argv.slice(2);
if (mode === "server") {
  if (version === "v1") await startV1Server();
  else if (version === "v2") await startV2Server();
  else throw new Error(`unknown version ${version}`);
} else if (mode === "client") {
  if (version === "v1") await runV1Client(transport, url);
  else if (version === "v2") await runV2Client(transport, url);
  else throw new Error(`unknown version ${version}`);
} else {
  throw new Error(`unknown mode ${mode}`);
}

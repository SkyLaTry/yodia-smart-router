import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, after } from "node:test";
import {
  engineListenHost,
  enginePort,
  engineSocketPath,
  engineUseUnixSocket,
  isExactPathEngineUrl,
  ysrHome,
} from "./paths.js";

const fixtureHome = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-uds-"));
const prevHome = process.env.YSR_HOME;
const prevTcp = process.env.YSR_ENGINE_TCP;
const prevSock = process.env.YSR_ENGINE_SOCK;
process.env.YSR_HOME = fixtureHome;

after(() => {
  if (prevHome === undefined) delete process.env.YSR_HOME;
  else process.env.YSR_HOME = prevHome;
  if (prevTcp === undefined) delete process.env.YSR_ENGINE_TCP;
  else process.env.YSR_ENGINE_TCP = prevTcp;
  if (prevSock === undefined) delete process.env.YSR_ENGINE_SOCK;
  else process.env.YSR_ENGINE_SOCK = prevSock;
  fs.rmSync(fixtureHome, { recursive: true, force: true });
});

test("ExactPath defaults to UNIX socket under YSR_HOME (TCP on win32)", () => {
  delete process.env.YSR_ENGINE_TCP;
  delete process.env.YSR_ENGINE_SOCK;
  assert.equal(ysrHome(), fixtureHome);
  if (process.platform === "win32") {
    assert.equal(engineUseUnixSocket(), false);
    assert.equal(engineListenHost(), "127.0.0.1");
    return;
  }
  assert.equal(engineUseUnixSocket(), true);
  assert.equal(engineSocketPath(), path.join(fixtureHome, "engine.sock"));
  assert.equal(engineListenHost(), engineSocketPath());
});

test("YSR_ENGINE_TCP=1 forces TCP 127.0.0.1", () => {
  process.env.YSR_ENGINE_TCP = "1";
  try {
    assert.equal(engineUseUnixSocket(), false);
    assert.equal(engineListenHost(), "127.0.0.1");
  } finally {
    delete process.env.YSR_ENGINE_TCP;
  }
});

test("isExactPathEngineUrl matches engine port", () => {
  const port = enginePort();
  assert.equal(isExactPathEngineUrl(`http://127.0.0.1:${port}/v1/models`), true);
  assert.equal(isExactPathEngineUrl(`http://127.0.0.1:${port}/health`), true);
  assert.equal(isExactPathEngineUrl("http://127.0.0.1:18765/v1/models"), false);
});

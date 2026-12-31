import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  clearOnlineSessionTrust,
  isOnlineSessionTrusted,
  markOnlineSessionTrusted,
  resetOnlineSessionTrustForTests,
} from "./onlineSessionTrust.js";

test("online session trust: HITL-once then trusted until clear", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-trust-"));
  const prevHome = process.env.YSR_HOME;
  const prevTtl = process.env.YSR_ONLINE_TRUST_TTL_MS;
  process.env.YSR_HOME = dir;
  process.env.YSR_ONLINE_TRUST_TTL_MS = String(60 * 60 * 1000);
  try {
    resetOnlineSessionTrustForTests();
    assert.equal(isOnlineSessionTrusted(), false);
    markOnlineSessionTrusted();
    assert.equal(isOnlineSessionTrusted(), true);
    /* disk row exists */
    const p = path.join(dir, "hitl", "online_trust.json");
    assert.ok(fs.existsSync(p));
    const row = JSON.parse(fs.readFileSync(p, "utf8")) as { trusted?: boolean };
    assert.equal(row.trusted, true);
    clearOnlineSessionTrust();
    assert.equal(isOnlineSessionTrusted(), false);
    assert.ok(!fs.existsSync(p));
  } finally {
    resetOnlineSessionTrustForTests();
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevTtl === undefined) delete process.env.YSR_ONLINE_TRUST_TTL_MS;
    else process.env.YSR_ONLINE_TRUST_TTL_MS = prevTtl;
  }
});

import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  completeHitlReply,
  listPendingHitl,
  writeOnlineConfirmRequest,
} from "../../router/src/presets.js";

test("HITL pending + reply roundtrip", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-hitl-"));
  const req = writeOnlineConfirmRequest(dir, "test", "online", "gpt-test");
  const pending = listPendingHitl(dir);
  assert.equal(pending.length, 1);
  assert.equal(pending[0].id, req.id);
  completeHitlReply(dir, req.id, { ok: true, accepted: true });
  const replyPath = path.join(dir, "reply", `${req.id}.json`);
  assert.ok(fs.existsSync(replyPath));
  const reply = JSON.parse(fs.readFileSync(replyPath, "utf8"));
  assert.equal(reply.accepted, true);
});

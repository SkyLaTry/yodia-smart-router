import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";

const prev = process.env.YSR_HOME;
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-specfb-"));
process.env.YSR_HOME = dir;
const { readSpecFeedback, writeSpecFeedback, recordSpecTimings } = await import("./specFeedback.js");

after(() => {
  if (prev === undefined) delete process.env.YSR_HOME;
  else process.env.YSR_HOME = prev;
  fs.rmSync(dir, { recursive: true, force: true });
});

test("writes and reads the accept ratio and width", () => {
  const w = writeSpecFeedback(0.32, 8);
  assert.equal(w?.width, 8);
  const r = readSpecFeedback();
  assert.equal(r?.acceptRatio, 0.32);
  assert.equal(r?.width, 8);
  assert.ok(r?.at);
});

test("clamps out-of-range values and rejects non-finite", () => {
  writeSpecFeedback(2, 99);
  const r = readSpecFeedback();
  assert.equal(r?.acceptRatio, 1);
  assert.equal(r?.width, 8);
  assert.equal(writeSpecFeedback(Number.NaN, 6), null);
  assert.equal(writeSpecFeedback(0.5, Number.NaN), null);
});

test("parses llama-server timings and persists acceptance", () => {
  const r = recordSpecTimings({ draft_n: 10, draft_n_accepted: 5, predicted_n: 8 }, 6);
  assert.equal(r?.acceptRatio, 0.5);
  assert.equal(r?.width, 6);
  assert.equal(recordSpecTimings(null, 6), null);
  assert.equal(recordSpecTimings({}, 6), null);
});

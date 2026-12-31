import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { resolveSpeculativeMode } from "./engineLaunch.js";
import { writeSpecFeedback } from "./specFeedback.js";

test("resolveSpeculativeMode follows persisted acceptance", () => {
  const prevHome = process.env.YSR_HOME;
  const prevNgram = process.env.YSR_NGRAM;
  const prevWidth = process.env.YSR_NGRAM_WIDTH;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-adaptive-"));
  process.env.YSR_HOME = dir;
  process.env.YSR_NGRAM = "1";
  delete process.env.YSR_NGRAM_WIDTH;
  const run = () =>
    resolveSpeculativeMode({
      targetPath: path.join(dir, "nonexistent.gguf"),
      draftPath: null,
      allowSpec: true,
      forceSpec: true,
      launch: { draftNMax: 0 } as never,
    });
  try {
    writeSpecFeedback(0.95, 8);
    assert.equal(run().draftNMax, 8);
    writeSpecFeedback(0.32, 8);
    assert.equal(run().draftNMax, 6);
    process.env.YSR_NGRAM_WIDTH = "4";
    assert.equal(run().draftNMax, 4);
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevNgram === undefined) delete process.env.YSR_NGRAM;
    else process.env.YSR_NGRAM = prevNgram;
    if (prevWidth === undefined) delete process.env.YSR_NGRAM_WIDTH;
    else process.env.YSR_NGRAM_WIDTH = prevWidth;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

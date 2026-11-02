import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { pickMatmulTensors, readGgufMeta } from "./gguf.js";

test("readGgufMeta parses TinyLlama smoke if present", () => {
  const p = path.join(
    os.homedir(),
    ".yodia-smart-router/models/tinyllama-1.1b-chat-q2k.gguf",
  );
  if (!fs.existsSync(p)) {
    console.log("skip: no smoke GGUF");
    return;
  }
  const meta = readGgufMeta(p);
  assert.ok(meta.tensorCount > 10);
  assert.ok(meta.version >= 2);
  const mats = pickMatmulTensors(meta, 5);
  assert.ok(mats.length >= 1);
});

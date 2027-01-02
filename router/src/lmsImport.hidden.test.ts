import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { importMagnitudeModels } from "./lmsImport.js";

test("peer scan skips hidden dirs (Magnitude .locks quarantine, LMS .internal)", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-hidden-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  const prevRoot = process.env.YSR_MAGNITUDE_MODELS;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  const root = path.join(dir, "magnitude-models");
  // Visible warehouse model — must register.
  const vis = path.join(root, "d.models--vendor--Thing");
  fs.mkdirSync(vis, { recursive: true });
  fs.writeFileSync(path.join(vis, "Thing-Q4_K_M.gguf"), "GGUF-visible");
  // Magnitude deletion quarantine — must never register.
  const lock = path.join(root, ".locks", "d.removals", "d.models--vendor--Thing");
  fs.mkdirSync(lock, { recursive: true });
  fs.writeFileSync(path.join(lock, "f.Thing-DFlash2-EQ4.gguf"), "GGUF-quarantined");
  // App-internal config dir — must never register.
  const internal = path.join(root, ".internal", "cfg");
  fs.mkdirSync(internal, { recursive: true });
  fs.writeFileSync(path.join(internal, "meta.gguf"), "GGUF-internal");
  process.env.YSR_MAGNITUDE_MODELS = root;
  try {
    const added = importMagnitudeModels();
    assert.deepEqual(
      added.map((r) => path.basename(r.path)).sort(),
      ["Thing-Q4_K_M.gguf"],
    );
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    if (prevRoot === undefined) delete process.env.YSR_MAGNITUDE_MODELS;
    else process.env.YSR_MAGNITUDE_MODELS = prevRoot;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
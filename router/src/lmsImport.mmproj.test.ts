import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  findCatalogModel,
  pruneMissingCatalogModels,
  upsertCatalogModel,
} from "./catalog.js";
import { buildProviderModels } from "./providerManifest.js";
import {
  findSiblingMmproj,
  importGgufPath,
  isMmprojGgufName,
} from "./lmsImport.js";

test("isMmprojGgufName catches prefix and mid-name LMS projectors", () => {
  assert.equal(isMmprojGgufName("mmproj-F16.gguf"), true);
  assert.equal(isMmprojGgufName("mmproj.gguf"), true);
  assert.equal(
    isMmprojGgufName("Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"),
    true,
  );
  assert.equal(isMmprojGgufName("foo.mmproj.bar.gguf"), true);
  assert.equal(
    isMmprojGgufName("Ternary-Bonsai-2-27B-Abliterated-v2-PQ2_0-MTP.gguf"),
    false,
  );
  assert.equal(isMmprojGgufName("Bonsai-27B-Q1_0.gguf"), false);
});

test("importGgufPath refuses mmproj; sibling attaches as mmproj_path", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-mmproj-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
  try {
    const peer = path.join(dir, "lms");
    fs.mkdirSync(peer);
    const primary = path.join(peer, "Family-27B-Q4_K_M.gguf");
    const mmproj = path.join(peer, "Family-27B-mmproj-Q8_0.gguf");
    fs.writeFileSync(primary, "GGUF-primary");
    fs.writeFileSync(mmproj, "GGUF-mmproj");
    assert.throws(() => importGgufPath(mmproj), /mmproj/);
    const row = importGgufPath(primary);
    assert.equal(row.path, primary);
    assert.equal(row.mmproj_path, mmproj);
    assert.equal(findSiblingMmproj(primary), mmproj);
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("prune + /v1/models path drops mid-name mmproj catalog rows", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-mmproj-list-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  const prevScan = process.env.YSR_SCAN_PEERS;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  process.env.YSR_SCAN_PEERS = "0";
  fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
  try {
    const primary = path.join(dir, "real.gguf");
    const mmproj = path.join(dir, "Real-Model-mmproj-Q8_0.gguf");
    fs.writeFileSync(primary, "GGUF-real");
    fs.writeFileSync(mmproj, "GGUF-mm");
    upsertCatalogModel({
      id: "real",
      name: "real",
      path: primary,
      bytes: 9,
      installed_at: new Date().toISOString(),
      owned: false,
    });
    upsertCatalogModel({
      id: "Real-Model-mmproj-Q8_0",
      name: "Real-Model-mmproj-Q8_0",
      path: mmproj,
      bytes: 8,
      installed_at: new Date().toISOString(),
      owned: false,
    });
    const removed = pruneMissingCatalogModels();
    assert.ok(removed >= 1);
    assert.equal(findCatalogModel("Real-Model-mmproj-Q8_0"), null);
    assert.equal(findCatalogModel("real")?.mmproj_path, mmproj);
    const listed = buildProviderModels({ scanPeers: false });
    const ids = listed.map((m) => m.id);
    assert.ok(ids.includes("engine/real"));
    assert.ok(!ids.some((id) => /mmproj/i.test(id)));
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    if (prevScan === undefined) delete process.env.YSR_SCAN_PEERS;
    else process.env.YSR_SCAN_PEERS = prevScan;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

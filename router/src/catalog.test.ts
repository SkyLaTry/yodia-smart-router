import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  readCatalog,
  upsertCatalogModel,
  catalogAsDiscovered,
  findCatalogModel,
  normalizeCatalogId,
  preferPrimaryCatalogModels,
  resolveCatalogModel,
} from "./catalog.js";
import { resolveLlamaServerBinary } from "./paths.js";

test("preferPrimaryCatalogModels drops -lms twin when native id exists", () => {
  const rows = preferPrimaryCatalogModels([
    { id: "Qwen3.8-27B-Q4_K_M" },
    { id: "Qwen3.8-27B-Q4_K_M-lms" },
    { id: "Inkling-2-Mini" },
  ]);
  assert.deepEqual(
    rows.map((r) => r.id),
    ["Qwen3.8-27B-Q4_K_M", "Inkling-2-Mini"],
  );
  assert.deepEqual(
    preferPrimaryCatalogModels([{ id: "Only-From-LMS-lms" }]).map((r) => r.id),
    ["Only-From-LMS-lms"],
  );
});

test("catalog registers and discovers engine models", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-cat-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  try {
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
    const gguf = path.join(process.env.YSR_ENGINE_CACHE, "demo.gguf");
    fs.writeFileSync(gguf, "GGUF-fake");
    upsertCatalogModel({
      id: "demo",
      name: "demo",
      path: gguf,
      bytes: 9,
      installed_at: new Date().toISOString(),
    });
    const cat = readCatalog();
    assert.equal(cat.models.length, 1);
    const disc = catalogAsDiscovered();
    assert.ok(disc.some((m) => m.virtualId === "engine/demo"));
    assert.equal(disc[0]?.store, "engine");
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("findCatalogModel accepts engine/ and local/engine/ chat ids", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-cat-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  try {
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
    const gguf = path.join(process.env.YSR_ENGINE_CACHE, "Bonsai-27B-Q1_0.gguf");
    fs.writeFileSync(gguf, "GGUF-fake");
    upsertCatalogModel({
      id: "Bonsai-27B-Q1_0",
      name: "Bonsai-27B-Q1_0",
      path: gguf,
      bytes: 9,
      installed_at: new Date().toISOString(),
    });
    assert.equal(normalizeCatalogId("engine/Bonsai-27B-Q1_0"), "Bonsai-27B-Q1_0");
    assert.equal(
      normalizeCatalogId("local/engine/Bonsai-27B-Q1_0"),
      "Bonsai-27B-Q1_0",
    );
    assert.equal(normalizeCatalogId("ysr:Bonsai-27B-Q1_0"), "Bonsai-27B-Q1_0");
    assert.equal(findCatalogModel("Bonsai-27B-Q1_0")?.id, "Bonsai-27B-Q1_0");
    assert.equal(findCatalogModel("engine/Bonsai-27B-Q1_0")?.id, "Bonsai-27B-Q1_0");
    assert.equal(findCatalogModel("ysr:Bonsai-27B-Q1_0")?.id, "Bonsai-27B-Q1_0");
    assert.equal(
      findCatalogModel("local/engine/Bonsai-27B-Q1_0")?.path,
      gguf,
    );
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("resolveCatalogModel heals missing AppData path onto live -lms twin", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-cat-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  try {
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
    const live = path.join(process.env.YSR_ENGINE_CACHE, "Bonsai-27B-Q1_0-peer.gguf");
    fs.writeFileSync(live, "GGUF-fake");
    upsertCatalogModel({
      id: "Bonsai-27B-Q1_0",
      name: "Bonsai-27B-Q1_0",
      path: path.join(dir, "missing-appdata.gguf"),
      bytes: 1,
      installed_at: new Date().toISOString(),
    });
    upsertCatalogModel({
      id: "Bonsai-27B-Q1_0-lms",
      name: "Bonsai-27B-Q1_0-lms",
      path: live,
      bytes: 9,
      installed_at: new Date().toISOString(),
    });
    const resolved = resolveCatalogModel("engine/Bonsai-27B-Q1_0");
    assert.equal(resolved?.id, "Bonsai-27B-Q1_0");
    assert.equal(resolved?.path, live);
    assert.equal(findCatalogModel("Bonsai-27B-Q1_0")?.path, live);
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("normalizeCatalogId strips nested prefixes and resolveCatalogModel matches by file path", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-cat-path-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = path.join(dir, "models");
  try {
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
    assert.equal(
      normalizeCatalogId("local/engine/ysr:Bonsai-27B-Q1_0"),
      "Bonsai-27B-Q1_0",
    );
    const blob = path.join(dir, "sha256-deadbeef");
    const mmproj = path.join(dir, "sha256-mmproj");
    fs.writeFileSync(blob, "GGUF-fake");
    fs.writeFileSync(mmproj, "GGUF-mmproj");
    upsertCatalogModel({
      id: "qwen3-vl-latest",
      name: "qwen3-vl:latest",
      path: blob,
      mmproj_path: mmproj,
      bytes: 9,
      installed_at: new Date().toISOString(),
    });
    const resolved = resolveCatalogModel(blob);
    assert.equal(resolved?.id, "qwen3-vl-latest");
    assert.equal(resolved?.mmproj_path, mmproj);
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("resolveLlamaServerBinary finds something on this machine", () => {
  const bin = resolveLlamaServerBinary();
  if (!bin) {
    // CI runners / fresh clones often have no llama-server on PATH.
    return;
  }
  assert.ok(bin, "expected a llama-server somewhere (LMS backend / lemonade)");
  assert.ok(fs.existsSync(bin!));
});

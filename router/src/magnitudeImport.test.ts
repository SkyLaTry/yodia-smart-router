import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, it } from "node:test";
import { findCatalogModel, writeCatalog } from "./catalog.js";
import { scanPeerModelStores } from "./discover.js";
import {
  importMagnitudeModels,
  magnitudeModelsRoot,
} from "./lmsImport.js";

const saved: Record<string, string | undefined> = {};
const keys = [
  "YSR_HOME",
  "YSR_ENGINE_CACHE",
  "YSR_MAGNITUDE_MODELS",
  "YSR_LMS_MODELS",
  "YSR_SCAN_PEERS",
  "YSR_SCAN_LMS",
  "YSR_SCAN_MAGNITUDE",
  "YSR_SCAN_OLLAMA",
  "YSR_SCAN_APPDATA",
];
const temps: string[] = [];

for (const k of keys) saved[k] = process.env[k];

afterEach(() => {
  for (const k of keys) {
    if (saved[k] === undefined) delete process.env[k];
    else process.env[k] = saved[k];
  }
  while (temps.length) {
    fs.rmSync(temps.pop()!, { recursive: true, force: true });
  }
});

function tempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  temps.push(dir);
  return dir;
}

describe("Magnitude peer store", () => {
  it("registers Magnitude GGUFs by path and skips mmproj", () => {
    const home = tempDir("ysr-magnitude-home-");
    const store = tempDir("ysr-magnitude-store-");
    process.env.YSR_HOME = home;
    process.env.YSR_ENGINE_CACHE = path.join(home, "models");
    process.env.YSR_MAGNITUDE_MODELS = store;
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });

    const weights = path.join(store, "hub", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    const mmproj = path.join(store, "hub", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
    fs.mkdirSync(path.dirname(weights), { recursive: true });
    fs.writeFileSync(weights, "GGUF-weights");
    fs.writeFileSync(mmproj, "GGUF-mmproj");

    assert.equal(magnitudeModelsRoot(), store);
    const rows = importMagnitudeModels();
    assert.equal(rows.length, 1);
    assert.equal(rows[0]?.path, weights);
    assert.equal(rows[0]?.mmproj_path, mmproj);
  });

  it("peer rescan imports from the Magnitude root without spawning it", () => {
    const home = tempDir("ysr-magnitude-scan-home-");
    const store = tempDir("ysr-magnitude-scan-store-");
    process.env.YSR_HOME = home;
    process.env.YSR_ENGINE_CACHE = path.join(home, "models");
    process.env.YSR_MAGNITUDE_MODELS = store;
    process.env.YSR_SCAN_LMS = "0";
    process.env.YSR_SCAN_OLLAMA = "0";
    process.env.YSR_SCAN_APPDATA = "0";
    delete process.env.YSR_SCAN_PEERS;
    delete process.env.YSR_SCAN_MAGNITUDE;
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
    writeCatalog({ models: [] });

    const weights = path.join(store, "hub", "Magnitude-Hosted-Q4_K_M.gguf");
    fs.mkdirSync(path.dirname(weights), { recursive: true });
    fs.writeFileSync(weights, "GGUF-weights");

    const touched = scanPeerModelStores({ force: true });
    assert.ok(touched >= 1);
    assert.equal(findCatalogModel("Magnitude-Hosted-Q4_K_M")?.path, weights);
  });
});

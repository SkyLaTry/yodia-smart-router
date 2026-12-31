import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, it } from "node:test";
import {
  peerStoresLikelyChanged,
  scanPeerModelStores,
} from "./discover.js";
import { writeCatalog } from "./catalog.js";

const prevHome = process.env.YSR_HOME;
const prevLms = process.env.YSR_LMS_MODELS;
const prevScan = process.env.YSR_SCAN_PEERS;
const temps: string[] = [];

afterEach(() => {
  if (prevHome === undefined) delete process.env.YSR_HOME;
  else process.env.YSR_HOME = prevHome;
  if (prevLms === undefined) delete process.env.YSR_LMS_MODELS;
  else process.env.YSR_LMS_MODELS = prevLms;
  if (prevScan === undefined) delete process.env.YSR_SCAN_PEERS;
  else process.env.YSR_SCAN_PEERS = prevScan;
  while (temps.length) {
    fs.rmSync(temps.pop()!, { recursive: true, force: true });
  }
});

describe("peerStoresLikelyChanged", () => {
  it("forces rescan when LMS gains a newer GGUF than catalog.json", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-peer-stale-"));
    temps.push(dir);
    const ysr = path.join(dir, "ysr");
    const lms = path.join(dir, "lms");
    fs.mkdirSync(path.join(ysr, "models"), { recursive: true });
    fs.mkdirSync(lms, { recursive: true });
    process.env.YSR_HOME = ysr;
    process.env.YSR_LMS_MODELS = lms;
    process.env.YSR_SCAN_OLLAMA = "0";
    process.env.YSR_SCAN_APPDATA = "0";

    writeCatalog({ models: [] });
    const catalog = path.join(ysr, "models", "catalog.json");
    const old = Date.now() - 60_000;
    fs.utimesSync(catalog, new Date(old), new Date(old));

    const gguf = path.join(lms, "Fresh-Model-Q4_K_M.gguf");
    /* Minimal file — import may fail GGUF meta; path register still upserts. */
    fs.writeFileSync(gguf, "GGUF" + "\0".repeat(64));
    const newer = Date.now() + 5_000;
    fs.utimesSync(gguf, new Date(newer), new Date(newer));

    assert.equal(peerStoresLikelyChanged(), true);
    const touched = scanPeerModelStores({ force: false });
    assert.ok(touched >= 1);
  });
});

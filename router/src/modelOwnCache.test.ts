import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  catalogAsDiscovered,
  findCatalogModel,
  pruneMissingCatalogModels,
  resolveCatalogModel,
  upsertCatalogModel,
} from "./catalog.js";
import {
  adoptPeerModelIntoOwnedCache,
  peerFileOldEnoughToAdopt,
} from "./modelOwnCache.js";

function withYsrHome(fn: (dir: string, models: string) => void): void {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-own-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  const prevAdopt = process.env.YSR_ADOPT_PEER_COPY;
  const prevAge = process.env.YSR_ADOPT_PEER_MIN_AGE_DAYS;
  const models = path.join(dir, "models");
  process.env.YSR_HOME = dir;
  process.env.YSR_ENGINE_CACHE = models;
  fs.mkdirSync(models, { recursive: true });
  try {
    fn(dir, models);
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    if (prevAdopt === undefined) delete process.env.YSR_ADOPT_PEER_COPY;
    else process.env.YSR_ADOPT_PEER_COPY = prevAdopt;
    if (prevAge === undefined) delete process.env.YSR_ADOPT_PEER_MIN_AGE_DAYS;
    else process.env.YSR_ADOPT_PEER_MIN_AGE_DAYS = prevAge;
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

/** Backdate mtime/atime so the peer looks aged-in (birthtime may be unavailable). */
function backdateFile(filePath: string, ageDays: number): void {
  const when = new Date(Date.now() - ageDays * 24 * 60 * 60 * 1000);
  fs.utimesSync(filePath, when, when);
}

test("pruneMissingCatalogModels drops rows whose weights are gone", () => {
  withYsrHome((_dir, models) => {
    const live = path.join(models, "keep.gguf");
    fs.writeFileSync(live, "GGUF-live");
    upsertCatalogModel({
      id: "keep",
      name: "keep",
      path: live,
      bytes: 9,
      installed_at: new Date().toISOString(),
      owned: true,
    });
    /* Unique stem — never a real LMS peer name (heal would keep the row). */
    const goneId = "ysr-test-gone-weights-zz9";
    upsertCatalogModel({
      id: goneId,
      name: goneId,
      path: path.join(_dir, "gone-lms", `${goneId}.gguf`),
      bytes: 1,
      installed_at: new Date().toISOString(),
      owned: false,
    });
    const removed = pruneMissingCatalogModels();
    assert.ok(removed >= 1);
    assert.equal(findCatalogModel(goneId), null);
    assert.equal(findCatalogModel("keep")?.path, live);
    const disc = catalogAsDiscovered();
    assert.ok(disc.every((m) => m.id !== goneId));
    assert.ok(disc.some((m) => m.id === "keep"));
  });
});

test("resolveCatalogModel removes stale primary when no peer twin exists", () => {
  withYsrHome((dir) => {
    upsertCatalogModel({
      id: "dead-peer",
      name: "dead-peer",
      path: path.join(dir, "missing.gguf"),
      bytes: 1,
      installed_at: new Date().toISOString(),
      owned: false,
    });
    assert.equal(resolveCatalogModel("engine/dead-peer"), null);
    assert.equal(findCatalogModel("dead-peer"), null);
  });
});

test("fresh peer GGUF is not copied (default 7-day gate)", () => {
  withYsrHome((dir) => {
    const peerDir = path.join(dir, "lmstudio-fake");
    fs.mkdirSync(peerDir, { recursive: true });
    const peer = path.join(peerDir, "fresh-peer.gguf");
    fs.writeFileSync(peer, "GGUF-fresh");
    const row = {
      id: "fresh-peer",
      name: "fresh-peer",
      path: peer,
      bytes: fs.statSync(peer).size,
      installed_at: new Date().toISOString(),
      owned: false as const,
    };
    upsertCatalogModel(row);
    assert.equal(peerFileOldEnoughToAdopt(peer), false);
    const out = adoptPeerModelIntoOwnedCache(row);
    assert.equal(out.path, peer);
    assert.equal(out.owned, false);
    assert.equal(findCatalogModel("fresh-peer")?.path, peer);
  });
});

test("adoptPeerModelIntoOwnedCache copies peer GGUF when aged ≥7 days", () => {
  withYsrHome((dir, models) => {
    const peerDir = path.join(dir, "lmstudio-fake");
    fs.mkdirSync(peerDir, { recursive: true });
    const peer = path.join(peerDir, "peer-model.gguf");
    fs.writeFileSync(peer, "GGUF-peer-weights-0123456789");
    backdateFile(peer, 8);
    const row = {
      id: "peer-model",
      name: "peer-model",
      path: peer,
      bytes: fs.statSync(peer).size,
      installed_at: new Date().toISOString(),
      owned: false as const,
    };
    upsertCatalogModel(row);
    assert.equal(peerFileOldEnoughToAdopt(peer), true);
    const adopted = adoptPeerModelIntoOwnedCache(row);
    assert.equal(adopted.owned, true);
    assert.ok(adopted.path.startsWith(models));
    assert.ok(fs.existsSync(adopted.path));
    assert.equal(
      fs.readFileSync(adopted.path, "utf8"),
      fs.readFileSync(peer, "utf8"),
    );
    assert.equal(adopted.peer_source_path, peer);
    assert.equal(findCatalogModel("peer-model")?.owned, true);
    assert.ok(fs.existsSync(peer));
  });
});

test("adoptPeerModelIntoOwnedCache respects YSR_ADOPT_PEER_COPY=0", () => {
  withYsrHome((dir) => {
    process.env.YSR_ADOPT_PEER_COPY = "0";
    const peer = path.join(dir, "no-copy.gguf");
    fs.writeFileSync(peer, "GGUF-x");
    backdateFile(peer, 30);
    const row = {
      id: "no-copy",
      name: "no-copy",
      path: peer,
      bytes: 6,
      installed_at: new Date().toISOString(),
      owned: false as const,
    };
    upsertCatalogModel(row);
    const out = adoptPeerModelIntoOwnedCache(row);
    assert.equal(out.path, peer);
    assert.equal(out.owned, false);
  });
});

test("YSR_ADOPT_PEER_MIN_AGE_DAYS=0 allows immediate copy", () => {
  withYsrHome((dir, models) => {
    process.env.YSR_ADOPT_PEER_MIN_AGE_DAYS = "0";
    const peer = path.join(dir, "instant.gguf");
    fs.writeFileSync(peer, "GGUF-instant");
    const row = {
      id: "instant",
      name: "instant",
      path: peer,
      bytes: fs.statSync(peer).size,
      installed_at: new Date().toISOString(),
      owned: false as const,
    };
    upsertCatalogModel(row);
    const adopted = adoptPeerModelIntoOwnedCache(row);
    assert.equal(adopted.owned, true);
    assert.ok(adopted.path.startsWith(models));
  });
});

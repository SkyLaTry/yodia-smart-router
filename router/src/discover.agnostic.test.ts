import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { resolveUpstream } from "./discover.js";
import type { DiscoveredModel } from "./types.js";

function withTempHome<T>(fn: (home: string) => T): T {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-auto-"));
  const prevHome = process.env.YSR_HOME;
  const prevCache = process.env.YSR_ENGINE_CACHE;
  process.env.YSR_HOME = home;
  process.env.YSR_ENGINE_CACHE = path.join(home, "models");
  try {
    fs.mkdirSync(process.env.YSR_ENGINE_CACHE, { recursive: true });
    return fn(home);
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCache === undefined) delete process.env.YSR_ENGINE_CACHE;
    else process.env.YSR_ENGINE_CACHE = prevCache;
    fs.rmSync(home, { recursive: true, force: true });
  }
}

function engine(id: string): DiscoveredModel {
  return {
    id,
    name: id,
    store: "engine",
    baseUrl: "http://engine.local",
    virtualId: `engine/${id}`,
    localPath: `/weights/${id}.gguf`,
  } as DiscoveredModel;
}

function writeCatalog(
  home: string,
  rows: Array<{ id: string; bytes: number; role: "target" | "draft" }>,
): void {
  fs.writeFileSync(
    path.join(home, "models", "catalog.json"),
    JSON.stringify({
      models: rows.map((r) => ({
        id: r.id,
        name: r.id,
        path: `/weights/${r.id}.gguf`,
        bytes: r.bytes,
        role: r.role,
        installed_at: new Date().toISOString(),
      })),
    }),
  );
}

test("auto selects largest non-draft by catalog bytes (name-agnostic)", () => {
  withTempHome((home) => {
    writeCatalog(home, [
      { id: "tiny-named-bonsai", bytes: 1_000, role: "target" },
      { id: "huge-generic", bytes: 50_000_000_000, role: "target" },
      { id: "medium-qwen-like", bytes: 10_000_000_000, role: "target" },
      { id: "big-draft", bytes: 60_000_000_000, role: "draft" },
    ]);
    const picked = resolveUpstream(
      [
        engine("tiny-named-bonsai"),
        engine("huge-generic"),
        engine("medium-qwen-like"),
        engine("big-draft"),
      ],
      "auto",
    );
    assert.equal(picked?.id, "huge-generic");
  });
});

test("auto ignores draft-role rows even when they are largest", () => {
  withTempHome((home) => {
    writeCatalog(home, [
      { id: "drafty", bytes: 99_000_000_000, role: "draft" },
      { id: "real", bytes: 5_000_000_000, role: "target" },
    ]);
    const picked = resolveUpstream(
      [engine("drafty"), engine("real")],
      "ysr/auto",
    );
    assert.equal(picked?.id, "real");
  });
});

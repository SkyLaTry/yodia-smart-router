import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildProviderModels,
  resolveCatalogContextLength,
  resolveCatalogReasoning,
} from "./providerManifest.js";
import { ggufLooksReasoning } from "./gguf.js";
import type { CatalogModel } from "./catalog.js";

test("advertises ysr/auto with at least the harness floor", () => {
  const models = buildProviderModels({ includeDrafts: true });
  const auto = models.find((m) => m.id === "ysr/auto");
  assert.ok(auto);
  assert.ok(
    (auto.contextLength || 0) >= 65_536,
    `auto ctx=${auto.contextLength}`,
  );
});

test("contextLength follows catalog/GGUF — never model id brand names", () => {
  const high: CatalogModel = {
    id: "SomeWeirdFinetune-XYZ",
    name: "SomeWeirdFinetune-XYZ",
    path: "/tmp/missing-does-not-matter.gguf",
    installed_at: new Date().toISOString(),
    context_length: 262_144,
  };
  const low: CatalogModel = {
    id: "Bonsai-27B-Q1_0",
    name: "Bonsai-27B-Q1_0",
    path: "/tmp/also-missing.gguf",
    installed_at: new Date().toISOString(),
    context_length: 8_192,
  };
  assert.equal(resolveCatalogContextLength(high), 262_144);
  assert.equal(resolveCatalogContextLength(low), 8_192);
});

test("missing GGUF context opens past 131k (never invents a mid-tier default)", () => {
  const a: CatalogModel = {
    id: "bonsai-marketing-name",
    name: "bonsai",
    path: "/tmp/no-such-a.gguf",
    installed_at: new Date().toISOString(),
  };
  const b: CatalogModel = {
    id: "totally-unknown-arch-v9",
    name: "unknown",
    path: "/tmp/no-such-b.gguf",
    installed_at: new Date().toISOString(),
  };
  assert.equal(
    resolveCatalogContextLength(a),
    resolveCatalogContextLength(b),
  );
  assert.ok(resolveCatalogContextLength(a) > 131_072);
});

test("catalog row with 262k GGUF window advertises full 262k", () => {
  const row: CatalogModel = {
    id: "any-model-id",
    name: "any",
    path: "/tmp/x.gguf",
    installed_at: new Date().toISOString(),
    context_length: 262_144,
  };
  assert.equal(resolveCatalogContextLength(row), 262_144);
});

test("reasoning flag ignores catalog id — requires chat template signals", () => {
  assert.equal(
    resolveCatalogReasoning({
      id: "Bonsai-27B-thinking-heretic",
      name: "Bonsai",
      path: "/tmp/no-file.gguf",
      installed_at: new Date().toISOString(),
    }),
    false,
  );
  assert.equal(
    ggufLooksReasoning({
      chatTemplate: "{% if enable_thinking %}<think>{% endif %}",
    }),
    true,
  );
  assert.equal(
    ggufLooksReasoning({ chatTemplate: "plain {{ messages }}" }),
    false,
  );
});

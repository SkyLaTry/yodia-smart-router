import assert from "node:assert/strict";
import { test } from "node:test";
import { DRAFT_PROFILES, resolveDraftModel } from "./draft.js";

test("DRAFT_PROFILES non-empty", () => {
  assert.ok(DRAFT_PROFILES.length >= 1);
});

test("resolveDraftModel source is env|catalog|auto|none", () => {
  const prev = process.env.YSR_DRAFT_GGUF;
  delete process.env.YSR_DRAFT_GGUF;
  delete process.env.YSR_DRAFT_MODEL_ID;
  const r = resolveDraftModel(null);
  assert.ok(
    ["none", "catalog_role", "auto_same_arch", "env"].includes(r.source),
  );
  if (prev) process.env.YSR_DRAFT_GGUF = prev;
});

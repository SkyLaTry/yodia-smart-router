import assert from "node:assert/strict";
import { test } from "node:test";
import { capabilityTagsForModel, scoreCandidates } from "./score.js";
import { looksLikePrismPrivatePacking } from "./ggufCompat.js";
import type { DiscoveredModel } from "./types.js";

function model(
  partial: Partial<DiscoveredModel> & Pick<DiscoveredModel, "id" | "store">,
): DiscoveredModel {
  return {
    name: partial.name || partial.id,
    baseUrl: partial.baseUrl || "http://127.0.0.1:0",
    virtualId: partial.virtualId || `${partial.store}/${partial.id}`,
    contextLength: partial.contextLength ?? 32768,
    localPath: partial.localPath,
    ...partial,
  };
}

test("MoE / dense ids are not demoted as Prism packings", () => {
  assert.equal(looksLikePrismPrivatePacking("Qwen3-30B-A3B-Q4_K_M"), false);
  assert.equal(looksLikePrismPrivatePacking("Mixtral-8x7B-Instruct-Q5_K_M"), false);
  assert.equal(looksLikePrismPrivatePacking("DeepSeek-V3-Q3_K_M"), false);
  assert.ok(looksLikePrismPrivatePacking("Ternary-Bonsai-PQ2_0-MTP"));
});

test("scoreCandidates prefers loadable GGUF over Prism PQ2 peer", () => {
  const ranked = scoreCandidates(
    [
      model({
        id: "Ternary-Bonsai-2-27B-Abliterated-v2-PQ2_0-MTP",
        store: "engine",
        name: "Ternary-Bonsai-PQ2",
      }),
      model({
        id: "tinyllama-1.1b-chat-q2k",
        store: "engine",
        name: "tinyllama",
      }),
    ],
    {
      promptChars: 40,
      wantsTools: false,
      wantsVision: false,
      qualityMode: "verified",
      jobFloorCtx: 4096,
      intent: "general",
      preferLocal: true,
    },
  );
  assert.ok(ranked.length >= 2);
  assert.equal(ranked[0]?.model.id, "tinyllama-1.1b-chat-q2k");
  assert.ok(
    ranked.some((r) => r.reasons.includes("prism_private_packing_needs_fork")),
  );
});

test("capabilityTagsForModel stays capability-word based (MoE ok)", () => {
  const tags = capabilityTagsForModel(
    model({ id: "qwen3-coder-moe-a3b", store: "engine" }),
  );
  assert.ok(tags.includes("coding"));
});

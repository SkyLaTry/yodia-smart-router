import assert from "node:assert/strict";
import { test } from "node:test";
import {
  capabilityTagsForModel,
  pickAutoRoute,
  scoreCandidates,
} from "./score.js";
import type { DiscoveredModel } from "./types.js";

function model(
  partial: Partial<DiscoveredModel> & Pick<DiscoveredModel, "id" | "store">,
): DiscoveredModel {
  return {
    name: partial.name || partial.id,
    baseUrl: partial.baseUrl || "http://127.0.0.1:0",
    virtualId: partial.virtualId || `${partial.store}/${partial.id}`,
    contextLength: partial.contextLength ?? 8192,
    localPath: partial.localPath,
    ...partial,
  };
}

test("capabilityTagsForModel: coding / roleplay from id words", () => {
  const coding = capabilityTagsForModel(
    model({ id: "qwen-coder-7b", store: "engine", name: "Qwen Coder" }),
  );
  assert.ok(coding.includes("coding"));
  const rp = capabilityTagsForModel(
    model({ id: "mistral-instruct-abliterated", store: "engine" }),
  );
  assert.ok(rp.includes("roleplay"));
});

test("scoreCandidates: roleplay prefers engine local", () => {
  const models = [
    model({ id: "chatty-instruct", store: "engine", name: "chatty-instruct" }),
    model({ id: "peer-chat", store: "lm_studio", name: "peer-chat" }),
  ];
  const ranked = scoreCandidates(models, {
    promptChars: 80,
    wantsTools: false,
    wantsVision: false,
    qualityMode: "verified",
    jobFloorCtx: 4096,
    intent: "roleplay",
    preferLocal: true,
    onlineAllowed: false,
  });
  assert.ok(ranked.length >= 1);
  assert.equal(ranked[0]?.model.store, "engine");
  assert.ok(
    ranked[0]?.reasons.some((r) =>
      r === "roleplay_prefer_engine" || r === "prefer_local" || r === "intent_roleplay_local",
    ),
  );
});

test("pickAutoRoute: coding prefers coding-tagged local over online", () => {
  const models = [
    model({ id: "deepseek-coder-v2", store: "engine", name: "deepseek-coder" }),
    model({ id: "generic-chat", store: "engine", name: "generic-chat" }),
  ];
  const pick = pickAutoRoute(models, {
    promptChars: 200,
    wantsTools: false,
    wantsVision: false,
    qualityMode: "verified",
    jobFloorCtx: 4096,
    intent: "coding",
    preferLocal: true,
    onlineAllowed: true,
  });
  assert.ok(pick);
  assert.equal(pick!.kind, "local");
  if (pick!.kind === "local") {
    assert.match(pick.candidate.model.id, /coder/i);
    assert.ok(pick.candidate.reasons.includes("intent_coding_tag"));
  }
});

test("pickAutoRoute: coding without coding-tag allows online when enabled", () => {
  const models = [
    model({ id: "tiny-chat", store: "engine", name: "tiny-chat" }),
  ];
  const pick = pickAutoRoute(models, {
    promptChars: 100,
    wantsTools: true,
    wantsVision: false,
    qualityMode: "verified",
    jobFloorCtx: 4096,
    intent: "coding",
    preferLocal: true,
    onlineAllowed: true,
  });
  assert.ok(pick);
  assert.equal(pick!.kind, "online");
  if (pick!.kind === "online") {
    assert.ok(pick.reasons.includes("no_local_coding_tag"));
  }
});

test("pickAutoRoute: roleplay stays local even when online allowed", () => {
  const models = [
    model({ id: "story-instruct", store: "engine", name: "story-instruct" }),
  ];
  const pick = pickAutoRoute(models, {
    promptChars: 400,
    wantsTools: false,
    wantsVision: false,
    qualityMode: "verified",
    jobFloorCtx: 4096,
    intent: "roleplay",
    preferLocal: true,
    onlineAllowed: true,
  });
  assert.ok(pick);
  assert.equal(pick!.kind, "local");
});

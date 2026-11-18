import fs from "node:fs";
import { planLoad } from "./loadPlanner.js";
import { probeHardware } from "./hardware.js";
import { readEngineProfile } from "./engineProfile.js";
import { findCatalogModel } from "./catalog.js";
import { readGgufMeta } from "./gguf.js";
import { resolveModelMaxCtx } from "./contextPlan.js";
import type { IntentKind } from "./autoIntent.js";
import { looksLikePrismPrivatePacking } from "./ggufCompat.js";
import type { DiscoveredModel, ScoredCandidate, QualityMode } from "./types.js";

export type JobHints = {
  promptChars: number;
  wantsTools: boolean;
  wantsVision: boolean;
  preferredStore?: string;
  qualityMode: QualityMode;
  jobFloorCtx: number;
  /** Per-turn intent for ysr/auto */
  intent?: IntentKind;
  /** Prefer local Engine/peers over online */
  preferLocal?: boolean;
  /** Online cloud may be considered for this turn */
  onlineAllowed?: boolean;
};

export type ModelCapabilityTag = "coding" | "roleplay" | "vision" | "chat";

export type AutoPick =
  | {
      kind: "local";
      candidate: ScoredCandidate;
    }
  | {
      kind: "online";
      score: number;
      reasons: string[];
    };

function estimateTokens(chars: number): number {
  return Math.ceil(chars / 4);
}

function resolveModelContextLength(model: DiscoveredModel): number {
  if (model.contextLength && model.contextLength > 0) {
    return model.contextLength;
  }
  const row = findCatalogModel(model.id);
  const p = row?.path || model.localPath;
  if (p && fs.existsSync(p)) {
    try {
      const meta = readGgufMeta(p);
      if (meta.contextLength && meta.contextLength > 0) return meta.contextLength;
    } catch {
      /* ignore */
    }
  }
  return resolveModelMaxCtx(row?.context_length);
}

function resolveLayerCount(model: DiscoveredModel): number {
  const row = findCatalogModel(model.id);
  const p = row?.path || model.localPath;
  if (p && fs.existsSync(p)) {
    try {
      const meta = readGgufMeta(p);
      if (meta.blockCount && meta.blockCount > 0) return meta.blockCount;
    } catch {
      /* ignore */
    }
  }
  return 32;
}

function modelBlob(model: DiscoveredModel): string {
  const row = findCatalogModel(model.id);
  return [
    model.id,
    model.name,
    model.localPath || "",
    row?.path || "",
    row?.name || "",
  ]
    .join(" ")
    .toLowerCase();
}

/**
 * Coarse capability tags from id/path only — capability words, not brand shortlists.
 */
export function capabilityTagsForModel(model: DiscoveredModel): ModelCapabilityTag[] {
  const blob = modelBlob(model);
  const tags: ModelCapabilityTag[] = ["chat"];
  if (
    /\b(coder|coding|code[-_]?llama|devstral|deepseek[-_]?coder|starcoder|qwen[-_]?coder|codestral|wizardcoder|codellama)\b/.test(
      blob,
    ) ||
    /[-_]code[-_]|[-_]coder[-_]|[-_]coding[-_]/.test(blob)
  ) {
    tags.push("coding");
  }
  if (
    /\b(instruct|chat|abliterated|uncensored|roleplay|rp[-_]|story|novel|nsfw)\b/.test(
      blob,
    )
  ) {
    tags.push("roleplay");
  }
  const row = findCatalogModel(model.id);
  if (row?.mmproj_path && fs.existsSync(row.mmproj_path)) {
    tags.push("vision");
  }
  return tags;
}

function weightBytesOf(model: DiscoveredModel): number {
  if (model.store === "engine" && model.localPath) {
    try {
      return fs.statSync(model.localPath).size;
    } catch {
      /* fall through */
    }
  }
  return findCatalogModel(model.id)?.bytes || 8 * 1024 ** 3;
}

/** Score local candidates — prefer Engine when EstimatePath profile is strong. */
export function scoreCandidates(
  models: DiscoveredModel[],
  job: JobHints,
): ScoredCandidate[] {
  const hw = probeHardware();
  const needCtx = Math.max(
    job.jobFloorCtx,
    estimateTokens(job.promptChars) * 2 + 4096,
  );
  const intent = job.intent || "general";
  const preferLocal = job.preferLocal !== false;

  const scored: ScoredCandidate[] = models.map((model) => {
    const reasons: string[] = [];
    let score = 10;
    const weightBytes = weightBytesOf(model);
    const nLayers = resolveLayerCount(model);
    const modelMaxCtx = resolveModelContextLength(model);
    const tags = capabilityTagsForModel(model);
    const plan = planLoad({
      weightBytes,
      modelMaxCtx,
      jobFloorCtx: job.jobFloorCtx,
      nLayers,
      hw,
      qualityMode: job.qualityMode,
    });

    if (model.store === "lm_studio") {
      score += 5;
      reasons.push("lm_studio_warm_bias");
    }
    if (model.store === "ollama") {
      score += 4;
      reasons.push("ollama");
    }
    if (model.store === "engine") {
      score += 8;
      reasons.push("yodia_engine");
      const prof = readEngineProfile(model.id);
      if (prof) {
        score += Math.round(prof.acceptRate * 10);
        reasons.push(`estimate_accept_${(prof.acceptRate * 100).toFixed(0)}pct`);
        if (prof.acceptRate >= 0.5) {
          score += 3;
          reasons.push("estimate_gate_ready");
        }
        if (prof.contextLength && prof.contextLength >= needCtx) {
          score += 2;
          reasons.push("gguf_ctx_meta");
        }
      }
    }
    if (model.store === "turboquant") {
      score += 1;
      reasons.push("turboquant_http_peer");
    }
    if (job.preferredStore && model.store === job.preferredStore) {
      score += 10;
      reasons.push("user_pref");
    }

    /* Intent / capability */
    if (intent === "coding" || intent === "tools") {
      if (tags.includes("coding")) {
        score += 14;
        reasons.push("intent_coding_tag");
      } else {
        score -= 2;
        reasons.push("not_coding_tagged");
      }
      if (job.wantsTools) {
        score += 3;
        reasons.push("tools");
      }
    } else if (intent === "roleplay") {
      if (tags.includes("roleplay") || tags.includes("chat")) {
        score += 10;
        reasons.push("intent_roleplay_local");
      }
      if (model.store === "engine") {
        score += 6;
        reasons.push("roleplay_prefer_engine");
      }
      if (preferLocal) {
        score += 4;
        reasons.push("prefer_local");
      }
    } else if (intent === "vision") {
      if (tags.includes("vision")) {
        score += 16;
        reasons.push("intent_vision_mmproj");
      } else {
        score -= 12;
        reasons.push("no_mmproj");
      }
    } else {
      /* general — prefer local engine, larger as soft tie-break later */
      if (model.store === "engine") {
        score += 4;
        reasons.push("general_engine");
      }
      if (preferLocal) {
        score += 2;
        reasons.push("prefer_local");
      }
    }

    if (job.wantsTools && intent !== "coding" && intent !== "tools") {
      score += 2;
      reasons.push("tools");
    }
    if (job.wantsVision && model.store === "engine") {
      const catRow = findCatalogModel(model.id);
      if (catRow?.mmproj_path && fs.existsSync(catRow.mmproj_path)) {
        score += 8;
        reasons.push("vision_mmproj");
      }
    }
    if (modelMaxCtx >= needCtx) {
      score += 6;
      reasons.push("ctx_fit");
    } else {
      score -= 4;
      reasons.push("ctx_tight");
    }
    if (plan.fitless) {
      score += 1;
      reasons.push("fitless_capable");
    }
    if (plan.speculative) {
      score += 1;
      reasons.push("speculative_ready");
    }
    if (!hw.cpuOnly && plan.nGpuLayers > 0) {
      score += 2;
      reasons.push(`gpu_${hw.backend}`);
    }
    /* Soft size tie-break (never the only signal for auto) */
    score += Math.min(4, Math.floor(weightBytes / (4 * 1024 ** 3)));

    /* Prism PQ2_0/PTQ1_0 need a forked llama-server — demote for stock ExactPath */
    if (
      looksLikePrismPrivatePacking(model.id) ||
      looksLikePrismPrivatePacking(model.name) ||
      looksLikePrismPrivatePacking(model.localPath || "")
    ) {
      score -= 40;
      reasons.push("prism_private_packing_needs_fork");
    }

    return { model, score, reasons, plan };
  });

  scored.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return weightBytesOf(b.model) - weightBytesOf(a.model);
  });
  return scored;
}

export function pickBest(
  models: DiscoveredModel[],
  job: JobHints,
): ScoredCandidate | null {
  const ranked = scoreCandidates(models, job);
  return ranked[0] || null;
}

/**
 * ysr/auto: pick best local, or online when coding/tools and online is allowed
 * and beats (or fills gap vs) local.
 */
export function pickAutoRoute(
  models: DiscoveredModel[],
  job: JobHints,
): AutoPick | null {
  const enginePeers = models.filter(
    (m) =>
      m.store === "engine" ||
      m.store === "lm_studio" ||
      m.store === "ollama" ||
      m.store === "llama_cpp" ||
      m.store === "turboquant",
  );
  const ranked = scoreCandidates(enginePeers, job);
  const best = ranked[0] || null;
  const intent = job.intent || "general";
  const onlineAllowed = Boolean(job.onlineAllowed);
  const tags = best ? capabilityTagsForModel(best.model) : [];

  let onlineScore = 0;
  const onlineReasons: string[] = [];
  if (onlineAllowed && (intent === "coding" || intent === "tools")) {
    onlineScore = 28;
    onlineReasons.push("online_coding_bias");
    if (!best || !tags.includes("coding")) {
      onlineScore += 12;
      onlineReasons.push("no_local_coding_tag");
    }
    if (intent === "tools") {
      onlineScore += 4;
      onlineReasons.push("online_tools");
    }
  } else if (onlineAllowed && intent === "general" && !best) {
    onlineScore = 15;
    onlineReasons.push("online_fallback_no_local");
  } else if (onlineAllowed && intent === "roleplay") {
    onlineScore = 8;
    onlineReasons.push("online_roleplay_discouraged");
  } else if (onlineAllowed && intent === "vision" && (!best || !tags.includes("vision"))) {
    onlineScore = 22;
    onlineReasons.push("online_vision_fallback");
  }

  if (onlineAllowed && onlineScore > (best?.score ?? 0)) {
    return { kind: "online", score: onlineScore, reasons: onlineReasons };
  }
  if (best) {
    return { kind: "local", candidate: best };
  }
  if (onlineAllowed) {
    return {
      kind: "online",
      score: Math.max(onlineScore, 10),
      reasons: onlineReasons.length ? onlineReasons : ["online_only"],
    };
  }
  return null;
}

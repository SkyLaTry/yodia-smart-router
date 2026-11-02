import fs from "node:fs";
import { planLoad } from "./loadPlanner.js";
import { probeHardware } from "./hardware.js";
import { readEngineProfile } from "./engineProfile.js";
import { findCatalogModel } from "./catalog.js";
import { readGgufMeta } from "./gguf.js";
import { resolveModelMaxCtx } from "./contextPlan.js";
import type { DiscoveredModel, ScoredCandidate, QualityMode } from "./types.js";

export type JobHints = {
  promptChars: number;
  wantsTools: boolean;
  wantsVision: boolean;
  preferredStore?: string;
  qualityMode: QualityMode;
  jobFloorCtx: number;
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

  const scored: ScoredCandidate[] = models.map((model) => {
    const reasons: string[] = [];
    let score = 10;
    const weightBytes =
      model.store === "engine" && model.localPath
        ? (() => {
            try {
              return fs.statSync(model.localPath!).size;
            } catch {
              return 8 * 1024 ** 3;
            }
          })()
        : findCatalogModel(model.id)?.bytes || 8 * 1024 ** 3;
    const nLayers = resolveLayerCount(model);
    const modelMaxCtx = resolveModelContextLength(model);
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
    /* TurboQuant: only mild bias when a live HTTP peer actually answered */
    if (model.store === "turboquant") {
      score += 1;
      reasons.push("turboquant_http_peer");
    }
    if (job.preferredStore && model.store === job.preferredStore) {
      score += 10;
      reasons.push("user_pref");
    }
    if (job.wantsTools) {
      score += 2;
      reasons.push("tools");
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

    return { model, score, reasons, plan };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored;
}

export function pickBest(
  models: DiscoveredModel[],
  job: JobHints,
): ScoredCandidate | null {
  const ranked = scoreCandidates(models, job);
  return ranked[0] || null;
}

/**
 * On-load EstimatePath profile for a catalog model (layer-shaped synthetic
 * tensors matching GGUF dims). Persists accept rates for scoring + status.
 */
import fs from "node:fs";
import path from "node:path";
import { calibrateSketchDim } from "./math/calibrate.js";
import { pipelineMatmul, type Tensor } from "./math/sketch.js";
import { pickMatmulTensors, readGgufMeta } from "./gguf.js";
import { ysrHome, ensureYsrDirs } from "./paths.js";
import type { QualityMode } from "./types.js";

export type LayerProfile = {
  name: string;
  rows: number;
  cols: number;
  accepted: boolean;
  kind: string;
  sketchDim: number;
  relResidual: number;
};

export type EngineModelProfile = {
  modelId: string;
  modelPath: string;
  architecture?: string;
  contextLength?: number;
  blockCount?: number;
  embeddingLength?: number;
  qualityMode: QualityMode;
  layers: LayerProfile[];
  acceptRate: number;
  meanRelResidual: number;
  profiled_at: string;
};

function profilePath(modelId: string): string {
  return path.join(ysrHome(), "profiles", `${sanitize(modelId)}.json`);
}

function sanitize(id: string): string {
  return id.replace(/[^a-zA-Z0-9._-]+/g, "_").slice(0, 120);
}

function randVec(n: number, seed: number): Float32Array {
  let s = seed >>> 0;
  const d = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    d[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
  }
  return d;
}

export function readEngineProfile(modelId: string): EngineModelProfile | null {
  try {
    return JSON.parse(
      fs.readFileSync(profilePath(modelId), "utf8"),
    ) as EngineModelProfile;
  } catch {
    return null;
  }
}

export function listEngineProfiles(): EngineModelProfile[] {
  const dir = path.join(ysrHome(), "profiles");
  if (!fs.existsSync(dir)) return [];
  const out: EngineModelProfile[] = [];
  for (const f of fs.readdirSync(dir)) {
    if (!f.endsWith(".json")) continue;
    try {
      out.push(
        JSON.parse(fs.readFileSync(path.join(dir, f), "utf8")) as EngineModelProfile,
      );
    } catch {
      /* skip */
    }
  }
  return out;
}

/**
 * Profile EstimatePath on tensors shaped like real GGUF weights.
 * Does not dequant weights (synthetic fill) — validates dim-aware accept rates.
 */
export function profileModelEstimatePath(
  modelId: string,
  modelPath: string,
  qualityMode: QualityMode = "verified",
): EngineModelProfile {
  ensureYsrDirs();
  fs.mkdirSync(path.join(ysrHome(), "profiles"), { recursive: true });

  const meta = readGgufMeta(modelPath);
  const shapes = pickMatmulTensors(meta, 10);
  const layers: LayerProfile[] = [];
  let accepts = 0;
  let relSum = 0;

  for (let i = 0; i < shapes.length; i++) {
    const sh = shapes[i]!;
    /* Cap research GEMM size for speed */
    const rows = Math.min(sh.rows, 128);
    const cols = Math.min(sh.cols, 256);
    const W: Tensor = {
      rows,
      cols,
      data: randVec(rows * cols, 1000 + i),
    };
    const x: Tensor = { rows: cols, cols: 1, data: randVec(cols, 2000 + i) };
    const cal = calibrateSketchDim(W, x, {
      qualityMode,
      kinds: ["factorized", "rangefinder", "sketch", "lowrank"],
      kMax: Math.min(64, Math.ceil(cols / 2)),
    });
    const pipe = pipelineMatmul(W, x, {
      sketchDim: cal.sketchDim,
      kinds: [cal.kind, "rangefinder", "sketch", "lowrank", "factorized"],
      relBudget:
        qualityMode === "turbo_research"
          ? 0.35
          : qualityMode === "calibrated"
            ? 0.2
            : 0.12,
    });
    if (pipe.accepted) accepts += 1;
    relSum += pipe.relResidual;
    layers.push({
      name: sh.name,
      rows: sh.rows,
      cols: sh.cols,
      accepted: pipe.accepted,
      kind: pipe.kind,
      sketchDim: cal.sketchDim,
      relResidual: pipe.relResidual,
    });
  }

  const n = layers.length || 1;
  const profile: EngineModelProfile = {
    modelId,
    modelPath,
    architecture: meta.architecture,
    contextLength: meta.contextLength,
    blockCount: meta.blockCount,
    embeddingLength: meta.embeddingLength,
    qualityMode,
    layers,
    acceptRate: accepts / n,
    meanRelResidual: relSum / n,
    profiled_at: new Date().toISOString(),
  };
  fs.writeFileSync(profilePath(modelId), JSON.stringify(profile, null, 2) + "\n");
  return profile;
}

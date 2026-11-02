/**
 * Human-readable roofline report for a model on this host.
 * Answers: what is the physical ceiling, and what has to change to hit a target.
 */
import { readGgufMeta } from "./gguf.js";
import {
  bandwidthProfile,
  decodeRoofline,
  describeBandwidth,
  feasibility,
  kvBytesPerToken,
  modelGeometry,
  activeWeightBytes,
} from "./roofline.js";

const GIB = 1024 ** 3;

export type RooflineReportOpts = {
  modelPath: string;
  targetTokensPerSecond?: number;
  contextSize?: number;
  kvPositions?: number;
  cacheType?: string;
  gpuFraction?: number;
  measuredTokensPerSecond?: number;
};

export function rooflineReport(opts: RooflineReportOpts): string {
  const meta = readGgufMeta(opts.modelPath);
  const geom = modelGeometry(meta);
  const bw = bandwidthProfile();
  const cacheType = opts.cacheType || "q8_0";
  const ctx = opts.contextSize ?? 65536;
  const kvPos = opts.kvPositions ?? Math.min(ctx, 1024);
  const gpuFraction = opts.gpuFraction ?? 1;
  const target = opts.targetTokensPerSecond ?? 200;

  const rl = decodeRoofline({
    geom,
    gpuFraction,
    kvPositions: kvPos,
    cacheType,
    bw,
    measuredTokensPerSecond: opts.measuredTokensPerSecond,
  });
  const fe = feasibility({
    geom,
    targetTokensPerSecond: target,
    gpuFraction,
    kvPositions: kvPos,
    cacheType,
    bw,
  });

  const kvPerTok = kvBytesPerToken(geom, cacheType);
  const kvFullCtx = (kvPerTok * ctx) / GIB;
  const lines: string[] = [];

  lines.push(`model      ${meta.path.split("/").pop()}`);
  lines.push(
    `arch       ${meta.architecture || "?"} layers=${geom.nLayers} ` +
      `n_embd=${meta.embeddingLength || "?"} heads=${meta.headCount || "?"}/${meta.headCountKv || "?"}kv`,
  );
  lines.push(`host       ${describeBandwidth(bw)}`);
  lines.push("");
  lines.push(`weights    ${(geom.weightBytes / GIB).toFixed(2)} GiB total`);
  if (geom.moe) {
    lines.push(
      `MoE        ${geom.expertUsedCount}/${geom.expertCount} experts active, ` +
        `expert tensors ${(geom.expertBytes / GIB).toFixed(2)} GiB`,
    );
  }
  lines.push(
    `active/tok ${(activeWeightBytes(geom) / GIB).toFixed(3)} GiB ` +
      `(${(gpuFraction * 100).toFixed(0)}% on GPU)`,
  );
  if (geom.hybrid) {
    lines.push(
      `hybrid     ${geom.kvLayers} full-attention layers + ${geom.ssmLayers} recurrent ` +
        `(${(geom.ssmStateBytes / (1024 * 1024)).toFixed(1)} MiB constant state)`,
    );
  }
  lines.push(
    `KV         ${(kvPerTok / 1024).toFixed(1)} KiB/token @${cacheType} → ` +
      `${kvFullCtx.toFixed(2)} GiB at ${ctx} ctx`,
  );
  lines.push("");
  lines.push(`ceiling    ${rl.maxTokensPerSecond.toFixed(1)} tok/s (bandwidth only, no speculation)`);
  if (opts.measuredTokensPerSecond) {
    lines.push(
      `measured   ${opts.measuredTokensPerSecond.toFixed(1)} tok/s = ` +
        `${((rl.achievedFraction || 0) * 100).toFixed(0)}% of ceiling`,
    );
  }
  lines.push(`bottleneck ${rl.bottleneck}`);
  lines.push("");
  lines.push(`target     ${target} tok/s → ${fe.feasible ? "REACHABLE" : "NOT REACHABLE as configured"}`);
  lines.push(`           ${fe.reason}`);
  for (const n of rl.notes) lines.push(`note       ${n}`);
  return lines.join("\n");
}

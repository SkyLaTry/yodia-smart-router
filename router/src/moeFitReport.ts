/**
 * MoE fit report — answers whether a MoE GGUF is runnable on a host and
 * what placement / speculative policy helps. Complements `engine placement`
 * with expert-layer budgeting (`--n-cpu-moe`).
 */
import { readGgufMeta } from "./gguf.js";
import {
  bandwidthProfile,
  decodeRoofline,
  kvBytesPerToken,
  modelGeometry,
} from "./roofline.js";
import { planMoePlacement, moeDecodeTraffic } from "./moePlan.js";
import { VRAM_HEADROOM_BYTES } from "./contextPlan.js";
import type { HardwareProbe } from "./hardware.js";

const GIB = 1024 ** 3;

export type MoeFitScenario = {
  vramGiB: number;
  ramGiB: number;
  contextSize: number;
  cacheType: string;
  placement: ReturnType<typeof planMoePlacement>;
  traffic: { gpuBytes: number; cpuBytes: number };
  predictedTokS: number;
  fitsDense: boolean;
  fitsWithOffload: boolean;
};

export type MoeFitReport = {
  modelPath: string;
  architecture: string;
  weightGiB: number;
  expertGiB: number;
  expertCount: number;
  expertUsed: number;
  isMoe: boolean;
  hostVramGiB: number;
  hostRamGiB: number;
  moeCacheAvailable: boolean;
  scenarios: MoeFitScenario[];
  notes: string[];
};

export type MoeFitOpts = {
  modelPath: string;
  hw?: Pick<HardwareProbe, "vramBytes" | "ramBytes">;
  /** VRAM budgets to simulate (GiB). Default: host + 8/12/24. */
  vramGiBList?: number[];
  contextSize?: number;
  cacheType?: string;
  moeCacheAvailable?: boolean;
};

export function buildMoeFitReport(opts: MoeFitOpts): MoeFitReport {
  const meta = readGgufMeta(opts.modelPath);
  const geom = modelGeometry(meta);
  const bw = bandwidthProfile();
  const cacheType = opts.cacheType || "q8_0";
  const ctx = opts.contextSize ?? 65_536;
  const kvPerTok = kvBytesPerToken(geom, cacheType);
  const kvBytes = ctx * kvPerTok;
  const hostVram = (opts.hw?.vramBytes || 0) / GIB;
  const hostRam = (opts.hw?.ramBytes || 32 * GIB) / GIB;

  const budgets = opts.vramGiBList?.length
    ? [...new Set(opts.vramGiBList)]
    : uniqueSorted([hostVram, 8, 12, 16, 24].filter((g) => g > 0));

  const notes: string[] = [];
  if (!geom.moe) {
    notes.push("dense model — MoE offload not applicable; use `engine placement`");
  } else if (!opts.moeCacheAvailable) {
    notes.push(
      "upstream llama-server has no --moe-cache yet; hybrid MoE uses --n-cpu-moe + placement",
    );
  }
  if (geom.moe && hostVram > 0 && hostVram < 12) {
    notes.push(
      "≤12 GiB VRAM: prefer IQ4/Q4_K_M target + ngram speculative; same-arch draft often does not fit",
    );
  }

  const scenarios: MoeFitScenario[] = [];
  for (const vramGiB of budgets) {
    const weightBudget = Math.max(
      0,
      vramGiB * GIB - VRAM_HEADROOM_BYTES - kvBytes,
    );
    const placement = planMoePlacement({ geom, weightBudgetBytes: weightBudget });
    const traffic = moeDecodeTraffic(geom, placement);
    const gpuFrac =
      traffic.gpuBytes + traffic.cpuBytes > 0
        ? traffic.gpuBytes / (traffic.gpuBytes + traffic.cpuBytes)
        : 1;
    const rl = decodeRoofline({
      geom,
      gpuFraction: gpuFrac,
      kvPositions: Math.min(ctx, 4096),
      cacheType,
      bw,
    });
    scenarios.push({
      vramGiB,
      ramGiB: hostRam,
      contextSize: ctx,
      cacheType,
      placement,
      traffic,
      predictedTokS: rl.maxTokensPerSecond,
      fitsDense: !placement.denseOverflow && placement.nCpuMoe === 0,
      fitsWithOffload: !placement.denseOverflow,
    });
  }

  return {
    modelPath: opts.modelPath,
    architecture: meta.architecture || "?",
    weightGiB: geom.weightBytes / GIB,
    expertGiB: geom.expertBytes / GIB,
    expertCount: geom.expertCount,
    expertUsed: geom.expertUsedCount,
    isMoe: Boolean(geom.moe),
    hostVramGiB: hostVram,
    hostRamGiB: hostRam,
    moeCacheAvailable: Boolean(opts.moeCacheAvailable),
    scenarios,
    notes,
  };
}

export function formatMoeFitReport(report: MoeFitReport): string {
  const lines: string[] = [];
  lines.push(`model        ${report.modelPath.split("/").pop()}`);
  lines.push(
    `arch         ${report.architecture}  MoE=${report.isMoe ? "yes" : "no"}`,
  );
  if (report.isMoe) {
    lines.push(
      `experts      ${report.expertUsed}/${report.expertCount} active  ` +
        `storage ${report.expertGiB.toFixed(2)} GiB of ${report.weightGiB.toFixed(2)} GiB`,
    );
  } else {
    lines.push(`weights      ${report.weightGiB.toFixed(2)} GiB`);
  }
  lines.push(
    `host         vram=${report.hostVramGiB.toFixed(1)} GiB  ram=${report.hostRamGiB.toFixed(1)} GiB`,
  );
  lines.push(
    `moe-cache    ${report.moeCacheAvailable ? "available in binary" : "not in binary (track upstream PR #24524)"}`,
  );
  lines.push("");
  lines.push("VRAM budget   n_cpu_moe   gpu experts   pred tok/s   fit");
  for (const s of report.scenarios) {
    const fit = s.fitsDense
      ? "full GPU"
      : s.fitsWithOffload
        ? "offload"
        : "overflow";
    lines.push(
      `${String(s.vramGiB.toFixed(0)).padStart(8)} GiB   ` +
        `${String(s.placement.nCpuMoe).padStart(9)}   ` +
        `${String(s.placement.gpuExpertLayers).padStart(11)}   ` +
        `${s.predictedTokS.toFixed(1).padStart(9)}   ${fit}`,
    );
  }
  if (report.notes.length) {
    lines.push("");
    for (const n of report.notes) lines.push(`note         ${n}`);
  }
  return lines.join("\n");
}

function uniqueSorted(nums: number[]): number[] {
  return [...new Set(nums.map((n) => Math.round(n * 10) / 10))].sort(
    (a, b) => a - b,
  );
}

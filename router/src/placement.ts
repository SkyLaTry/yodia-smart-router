/**
 * Cost-model-driven tensor placement across GPU / RAM / NVMe.
 *
 * The standard approach (`-ngl N`) places whole layers by index, which assumes
 * every byte is equally worth its VRAM. Decode does not work that way: the time
 * a tensor costs is `bytes x amplification / bandwidth(tier)`, where
 * amplification is the fraction of it read per token (see `tensorCensus.ts`).
 *
 * Minimizing predicted decode time subject to tier capacities is a knapsack
 * whose value density is `amplification x (1/BW_slow - 1/BW_fast)`. The
 * bandwidth term is identical for every tensor, so the density ordering reduces
 * to amplification alone, and a single descending sort filling GPU, then RAM,
 * then disk is optimal for the linear cost model.
 *
 * Consequences that layer-index packing cannot express:
 *   - a gathered embedding table is evicted before any weight that is read
 *   - routed MoE experts are evicted before dense weights, because a token
 *     touches only `expert_used / expert_count` of them
 *   - a model far larger than VRAM keeps its *hottest* bytes resident rather
 *     than its lowest-numbered layers
 */
import type { Census, TensorEntry } from "./tensorCensus.js";
import type { BandwidthProfile } from "./roofline.js";
import { describeOrbit, planOrbit, type OrbitPlan } from "./orbit.js";

export type Tier = "gpu" | "ram" | "disk";

export type TierCapacity = {
  /** Bytes available for weights on the GPU, after KV and headroom. */
  gpuBytes: number;
  /** Bytes of host RAM usable for weights. */
  ramBytes: number;
};

export type Placement = {
  assignment: Map<string, Tier>;
  bytesByTier: Record<Tier, number>;
  /** Per-token traffic charged to each tier. */
  trafficByTier: Record<Tier, number>;
  /** Predicted decode seconds per token, excluding fixed graph cost. */
  secondsPerToken: number;
  predictedTokensPerSecond: number;
  /** Tensors moved off the GPU, in eviction order. */
  evicted: TensorEntry[];
  /** True when the model does not fit GPU+RAM and pages from disk. */
  fitless: boolean;
  /** Tropical (max-plus) schedule over the decode cycle. */
  orbit: OrbitPlan;
};

/**
 * Residency groups, ordered by how much decode time each byte of fast memory
 * buys.
 *
 * Tensors are grouped by (amplification, layer) and placed atomically. Without
 * that, a greedy first-fit leaves half of a layer on the GPU and half in host
 * memory, and every token then pays a device round trip mid-layer — a cost the
 * linear bandwidth model does not see. Grouping keeps each layer whole while
 * still allowing finer eviction across amplification classes, which is where
 * the actual savings are.
 */
function residencyGroups(census: Census): TensorEntry[][] {
  const groups = new Map<string, TensorEntry[]>();
  for (const t of census.tensors) {
    const key = `${t.amplification}|${t.layer ?? "model"}`;
    const list = groups.get(key) || [];
    list.push(t);
    groups.set(key, list);
  }
  return [...groups.values()].sort((ga, gb) => {
    const a = ga[0]!;
    const b = gb[0]!;
    if (b.amplification !== a.amplification) return b.amplification - a.amplification;
    const la = a.layer ?? -1;
    const lb = b.layer ?? -1;
    if (la !== lb) return la - lb;
    return a.name < b.name ? -1 : 1;
  });
}

export function planPlacement(opts: {
  census: Census;
  capacity: TierCapacity;
  bw: BandwidthProfile;
  /** Force everything off the GPU (CPU compute mode). */
  cpuOnly?: boolean;
}): Placement {
  const groups = residencyGroups(opts.census);
  const assignment = new Map<string, Tier>();
  const bytesByTier: Record<Tier, number> = { gpu: 0, ram: 0, disk: 0 };
  const trafficByTier: Record<Tier, number> = { gpu: 0, ram: 0, disk: 0 };
  const evicted: TensorEntry[] = [];

  const gpuCap = opts.cpuOnly ? 0 : Math.max(0, opts.capacity.gpuBytes);
  const ramCap = Math.max(0, opts.capacity.ramBytes);
  /* Once a group is displaced, later groups are colder and stay displaced. */
  let gpuClosed = opts.cpuOnly === true;

  for (const group of groups) {
    const groupBytes = group.reduce((s, t) => s + t.bytes, 0);
    let tier: Tier;
    if (!gpuClosed && bytesByTier.gpu + groupBytes <= gpuCap) {
      tier = "gpu";
    } else {
      gpuClosed = true;
      tier = bytesByTier.ram + groupBytes <= ramCap ? "ram" : "disk";
    }
    for (const t of group) {
      assignment.set(t.name, tier);
      bytesByTier[tier] += t.bytes;
      trafficByTier[tier] += t.bytes * t.amplification;
      if (tier !== "gpu") evicted.push(t);
    }
  }

  const GIB = 1024 ** 3;
  const gpuBw = opts.bw.gpuGiBs > 0 ? opts.bw.gpuGiBs * GIB : 1;
  const ramBw = Math.max(1, opts.bw.ramGiBs * GIB);
  const diskBw = Math.max(1, opts.bw.diskGiBs * GIB);

  const seconds =
    trafficByTier.gpu / gpuBw +
    trafficByTier.ram / ramBw +
    trafficByTier.disk / diskBw;

  const orbit = planOrbit({
    tensors: opts.census.tensors,
    assignment,
    bw: opts.bw,
  });

  return {
    assignment,
    bytesByTier,
    trafficByTier,
    secondsPerToken: seconds,
    predictedTokensPerSecond: seconds > 0 ? 1 / seconds : 0,
    evicted,
    fitless: bytesByTier.disk > 0,
    orbit,
  };
}

/** Escape a tensor name for use inside a llama.cpp `-ot` regex. */
function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Compress a set of tensor names into few `-ot` patterns.
 *
 * Names sharing a leaf are collapsed into one alternation over layer indices,
 * so a 60-layer MoE needs a handful of patterns rather than hundreds.
 */
export function compressPatterns(names: string[]): string[] {
  const byLeaf = new Map<string, number[]>();
  const standalone: string[] = [];

  for (const n of names) {
    const m = /^blk\.(\d+)\.(.+)$/.exec(n);
    if (!m) {
      standalone.push(`^${escapeRe(n)}$`);
      continue;
    }
    const layer = Number(m[1]);
    const leaf = m[2]!;
    const list = byLeaf.get(leaf) || [];
    list.push(layer);
    byLeaf.set(leaf, list);
  }

  const out = [...standalone];
  for (const [leaf, layers] of byLeaf) {
    const uniq = [...new Set(layers)].sort((a, b) => a - b);
    out.push(`^blk\\.(${uniq.join("|")})\\.${escapeRe(leaf)}$`);
  }
  return out;
}

/**
 * llama.cpp arguments realizing a placement.
 *
 * `-ngl` keeps every layer eligible for the GPU and `-ot` then pins the evicted
 * tensors to the host, which is the only way to express a placement that does
 * not fall on a layer boundary.
 */
export function placementLaunchArgs(
  placement: Placement,
  opts?: { maxPatterns?: number },
): string[] {
  const cpuNames: string[] = [];
  for (const [name, tier] of placement.assignment) {
    if (tier !== "gpu") cpuNames.push(name);
  }
  if (!cpuNames.length) return [];

  const patterns = compressPatterns(cpuNames);
  const limit = opts?.maxPatterns ?? 64;
  if (patterns.length > limit) return [];
  return ["-ot", patterns.map((p) => `${p}=CPU`).join(",")];
}

/** One-line summary for logs and telemetry. */
export function describePlacement(p: Placement): string {
  const gib = (b: number) => (b / 1024 ** 3).toFixed(2);
  return (
    `gpu=${gib(p.bytesByTier.gpu)} GiB ram=${gib(p.bytesByTier.ram)} GiB ` +
    `disk=${gib(p.bytesByTier.disk)} GiB evicted=${p.evicted.length} ` +
    `predicted=${p.predictedTokensPerSecond.toFixed(1)} tok/s` +
    `${p.fitless ? " fitless" : ""} ${describeOrbit(p.orbit)}`
  );
}

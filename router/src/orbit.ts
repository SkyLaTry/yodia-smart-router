/**
 * Orbit: decode as a cycle, cost as tropical (max-plus) algebra.
 *
 * A token walks layers 0..N-1 in a fixed order — a closed loop, like a
 * heartbeat or a peristaltic wave. The linear model used for placement adds
 * transfer time to compute time. That is the sequential (⊗-only) bound.
 *
 * A machine that can move the next layer while computing the current one
 * lives in the tropical semiring:
 *
 *   a ⊕ b  = max(a, b)     // parallel: the slower of two concurrent jobs
 *   a ⊗ b  = a + b         // sequential: one after the other
 *
 * so a beat costs  compute ⊕ transfer_next, and the token costs the product
 * of its beats. If every transfer hides behind compute, spilled layers cost
 * the same as resident ones — the "bigger on the inside" bound. That is the
 * ceiling, not a claim that llama.cpp already double-buffers; the sequential
 * number is what a blocking copy pays today.
 *
 * What we *can* do now is warm the orbit: page-cache the evicted ranges in
 * the order decode will fault them, instead of the start of the GGUF (usually
 * embeddings — the cheapest gather in the file).
 */
import type { TensorEntry } from "./tensorCensus.js";
import type { BandwidthProfile } from "./roofline.js";

type Tier = "gpu" | "ram" | "disk";

const GIB = 1024 ** 3;

/** Parallel composition — the slower of two concurrent jobs. */
export function tropAdd(a: number, b: number): number {
  return a > b ? a : b;
}

/** Sequential composition — one job after the other. */
export function tropMul(a: number, b: number): number {
  return a + b;
}

export type OrbitBeat = {
  layer: number | null;
  tier: Tier;
  bytes: number;
  traffic: number;
  computeSeconds: number;
  transferSeconds: number;
};

export type FileRange = {
  offset: number;
  bytes: number;
  layer: number | null;
};

export type OrbitPlan = {
  beats: OrbitBeat[];
  residentTraffic: number;
  sequentialSeconds: number;
  pipelinedSeconds: number;
  hiddenSeconds: number;
  hideRatio: number;
  predictedTokensPerSecond: number;
  pipelinedTokensPerSecond: number;
  /**
   * Linear cost after orbit prefetch has promoted disk pages into RAM.
   * This is the bound we can actually chase today.
   */
  warmedSeconds: number;
  warmedTokensPerSecond: number;
  worthPipelining: boolean;
};

function bwBytes(giBs: number): number {
  return Math.max(1, giBs * GIB);
}

function groupEvicted(
  tensors: TensorEntry[],
  assignment: Map<string, Tier>,
): Map<string, TensorEntry[]> {
  const groups = new Map<string, TensorEntry[]>();
  for (const t of tensors) {
    const tier = assignment.get(t.name);
    if (!tier || tier === "gpu") continue;
    const key = `${t.layer ?? "model"}`;
    const list = groups.get(key) || [];
    list.push(t);
    groups.set(key, list);
  }
  return groups;
}

/**
 * Ordered beats: model-level tensors first, then layers 0..N. That is the
 * path a decode step actually walks.
 */
export function orbitBeats(
  tensors: TensorEntry[],
  assignment: Map<string, Tier>,
  bw: BandwidthProfile,
): { beats: OrbitBeat[]; residentTraffic: number } {
  const groups = groupEvicted(tensors, assignment);
  const keys = [...groups.keys()].sort((a, b) => {
    if (a === "model") return -1;
    if (b === "model") return 1;
    return Number(a) - Number(b);
  });

  const gpuBw = bwBytes(bw.gpuGiBs);
  const diskBw = bwBytes(bw.diskGiBs);
  const pcieBw = bwBytes(bw.pcieGiBs > 0 ? bw.pcieGiBs : 12);

  const beats: OrbitBeat[] = [];
  for (const key of keys) {
    const group = groups.get(key)!;
    let bytes = 0;
    let traffic = 0;
    let diskBytes = 0;
    let ramBytes = 0;
    for (const t of group) {
      bytes += t.bytes;
      traffic += t.bytes * t.amplification;
      const tier = assignment.get(t.name);
      if (tier === "disk") diskBytes += t.bytes;
      else ramBytes += t.bytes;
    }
    const tier: Tier = diskBytes >= ramBytes ? "disk" : "ram";
    /* Once staged, compute is a GPU matvec of the traffic. */
    const computeSeconds = traffic / gpuBw;
    /* Getting the group onto the GPU: disk→RAM is already paid if cached;
     * the unavoidable hop is PCIe, plus disk if the page is cold. */
    const transferSeconds =
      (diskBytes > 0 ? diskBytes / diskBw : 0) +
      (bytes > 0 ? bytes / pcieBw : 0);
    beats.push({
      layer: key === "model" ? null : Number(key),
      tier,
      bytes,
      traffic,
      computeSeconds,
      transferSeconds,
    });
  }

  let residentTraffic = 0;
  for (const t of tensors) {
    if (assignment.get(t.name) === "gpu") {
      residentTraffic += t.bytes * t.amplification;
    }
  }

  return { beats, residentTraffic };
}

export function planOrbit(opts: {
  tensors: TensorEntry[];
  assignment: Map<string, Tier>;
  bw: BandwidthProfile;
}): OrbitPlan {
  const { beats, residentTraffic } = orbitBeats(
    opts.tensors,
    opts.assignment,
    opts.bw,
  );
  const gpuBw = bwBytes(opts.bw.gpuGiBs);
  const residentSeconds = residentTraffic / gpuBw;

  /* Sequential: every transfer then every compute, plus resident traffic. */
  let sequential = residentSeconds;
  for (const b of beats) {
    sequential = tropMul(sequential, tropMul(b.transferSeconds, b.computeSeconds));
  }

  /*
   * Pipelined: prologue transfers beat 0; each beat then costs
   * compute ⊕ transfer_next. Resident GPU work runs throughout and is
   * sequential with the pipeline only at the ends — charged once up front.
   */
  let pipelined = residentSeconds;
  if (beats.length) {
    pipelined = tropMul(pipelined, beats[0]!.transferSeconds);
    for (let i = 0; i < beats.length; i++) {
      const nextXfer =
        i + 1 < beats.length ? beats[i + 1]!.transferSeconds : 0;
      pipelined = tropMul(
        pipelined,
        tropAdd(beats[i]!.computeSeconds, nextXfer),
      );
    }
  }

  const hidden = Math.max(0, sequential - pipelined);
  const transferTotal = beats.reduce((s, b) => s + b.transferSeconds, 0);
  const hideRatio = transferTotal > 0 ? hidden / transferTotal : 0;

  /* Orbit prefetch promotes disk pages into RAM. Charge that traffic at RAM. */
  const ramBw = bwBytes(opts.bw.ramGiBs);
  let spilledTraffic = 0;
  for (const b of beats) spilledTraffic += b.traffic;
  const warmed = residentSeconds + spilledTraffic / ramBw;

  return {
    beats,
    residentTraffic,
    sequentialSeconds: sequential,
    pipelinedSeconds: pipelined,
    hiddenSeconds: hidden,
    hideRatio,
    predictedTokensPerSecond:
      sequential > 0 ? 1 / sequential : 0,
    pipelinedTokensPerSecond:
      pipelined > 0 ? 1 / pipelined : 0,
    warmedSeconds: warmed,
    warmedTokensPerSecond: warmed > 0 ? 1 / warmed : 0,
    worthPipelining: hideRatio >= 0.1 && beats.length >= 2,
  };
}

/**
 * File ranges decode will fault, in walk order. Adjacent tensors that share
 * a layer and sit next to each other on disk are merged so prefetch is a
 * handful of sequential reads rather than one syscall per tensor.
 */
export function orbitRanges(
  tensors: TensorEntry[],
  assignment: Map<string, Tier>,
  opts?: { maxBytes?: number },
): FileRange[] {
  const spilled = tensors
    .filter((t) => {
      const tier = assignment.get(t.name);
      return tier && tier !== "gpu" && typeof t.fileOffset === "number";
    })
    .sort((a, b) => {
      const la = a.layer ?? -1;
      const lb = b.layer ?? -1;
      if (la !== lb) return la - lb;
      return (a.fileOffset ?? 0) - (b.fileOffset ?? 0);
    });

  const maxBytes = opts?.maxBytes ?? 512 * 1024 * 1024;
  const out: FileRange[] = [];
  let used = 0;
  for (const t of spilled) {
    if (used >= maxBytes) break;
    const take = Math.min(t.bytes, maxBytes - used);
    const prev = out[out.length - 1];
    const start = t.fileOffset!;
    if (
      prev &&
      prev.layer === t.layer &&
      prev.offset + prev.bytes === start
    ) {
      prev.bytes += take;
    } else {
      out.push({ offset: start, bytes: take, layer: t.layer });
    }
    used += take;
  }
  return out;
}

export function describeOrbit(o: OrbitPlan): string {
  const hide = (o.hideRatio * 100).toFixed(0);
  return (
    `orbit beats=${o.beats.length} hide=${hide}% ` +
    `seq=${o.predictedTokensPerSecond.toFixed(1)} ` +
    `warm=${o.warmedTokensPerSecond.toFixed(1)} ` +
    `pipe=${o.pipelinedTokensPerSecond.toFixed(1)} tok/s` +
    (o.worthPipelining ? " (pipeline-worth)" : "")
  );
}

/**
 * Mixture-of-Experts weight placement.
 *
 * A MoE model splits into two very different populations:
 *
 *   dense   — attention, norms, embeddings, router gates. Small, and touched by
 *             every token, so it belongs in VRAM.
 *   experts — routed FFN blocks. Enormous in total, but only `expert_used` of
 *             `expert_count` fire per token, so the *read* cost is a small
 *             fraction of the *storage* cost.
 *
 * Keeping dense on GPU and spilling expert tensors to host memory is what makes
 * a trillion-parameter model loadable on a 24 GiB card: storage scales with the
 * total, bandwidth scales only with the active set. llama.cpp exposes this as
 * `--n-cpu-moe N` (experts of the first N layers stay on CPU).
 */
import type { ModelGeometry } from "./roofline.js";

export type MoePlacement = {
  /** Layers whose expert tensors stay in host RAM (llama.cpp --n-cpu-moe). */
  nCpuMoe: number;
  /** Layers keeping their experts in VRAM. */
  gpuExpertLayers: number;
  /** Expert bytes resident in VRAM after placement. */
  gpuExpertBytes: number;
  /** Expert bytes served from host RAM. */
  cpuExpertBytes: number;
  /** Dense (always-active) bytes, which are kept on GPU whenever they fit. */
  denseBytes: number;
  /** True when the dense trunk alone cannot fit the VRAM budget. */
  denseOverflow: boolean;
  reason: string;
};

/**
 * Choose how many layers hand their experts to the CPU.
 *
 * Strategy: reserve VRAM for the dense trunk and the KV cache first, then buy
 * back as many GPU-resident expert layers as the remaining budget allows. Every
 * expert layer promoted to VRAM removes host-memory traffic from the critical
 * path of any token that routes into it.
 */
export function planMoePlacement(opts: {
  geom: ModelGeometry;
  /** VRAM available for weights after KV and headroom are subtracted. */
  weightBudgetBytes: number;
}): MoePlacement {
  const { geom } = opts;
  const budget = Math.max(0, opts.weightBudgetBytes);
  const nLayers = Math.max(1, geom.nLayers);

  if (!geom.moe || geom.expertBytes <= 0) {
    return {
      nCpuMoe: 0,
      gpuExpertLayers: nLayers,
      gpuExpertBytes: 0,
      cpuExpertBytes: 0,
      denseBytes: geom.weightBytes,
      denseOverflow: geom.weightBytes > budget,
      reason: "dense model — no expert placement needed",
    };
  }

  const denseBytes = Math.max(0, geom.weightBytes - geom.expertBytes);
  const perLayerExpert = geom.expertBytes / nLayers;

  if (denseBytes > budget) {
    return {
      nCpuMoe: nLayers,
      gpuExpertLayers: 0,
      gpuExpertBytes: 0,
      cpuExpertBytes: geom.expertBytes,
      denseBytes,
      denseOverflow: true,
      reason:
        `dense trunk ${(denseBytes / 1024 ** 3).toFixed(1)} GiB exceeds the ` +
        `${(budget / 1024 ** 3).toFixed(1)} GiB weight budget — all experts on CPU ` +
        `and some dense layers must spill too`,
    };
  }

  const spare = budget - denseBytes;
  const gpuExpertLayers = Math.max(
    0,
    Math.min(nLayers, Math.floor(spare / Math.max(1, perLayerExpert))),
  );
  const nCpuMoe = nLayers - gpuExpertLayers;

  return {
    nCpuMoe,
    gpuExpertLayers,
    gpuExpertBytes: gpuExpertLayers * perLayerExpert,
    cpuExpertBytes: nCpuMoe * perLayerExpert,
    denseBytes,
    denseOverflow: false,
    reason:
      nCpuMoe === 0
        ? "entire model fits in VRAM — no expert offload"
        : `dense trunk + ${gpuExpertLayers}/${nLayers} expert layers in VRAM, ` +
          `${nCpuMoe} expert layers served from host RAM`,
  };
}

/**
 * Expected decode bytes crossing each tier for one token under a placement.
 * Routed experts are sampled uniformly, which is the conservative assumption —
 * real routing has hot experts and does better once a cache warms.
 */
export function moeDecodeTraffic(
  geom: ModelGeometry,
  placement: MoePlacement,
): { gpuBytes: number; cpuBytes: number } {
  if (!geom.moe || geom.expertBytes <= 0) {
    return { gpuBytes: geom.weightBytes, cpuBytes: 0 };
  }
  const activeFrac = Math.min(
    1,
    geom.expertUsedCount / Math.max(1, geom.expertCount),
  );
  return {
    gpuBytes: placement.denseBytes + placement.gpuExpertBytes * activeFrac,
    cpuBytes: placement.cpuExpertBytes * activeFrac,
  };
}

/** llama.cpp arguments implementing a placement. */
export function moeLaunchArgs(placement: MoePlacement): string[] {
  if (placement.nCpuMoe <= 0) return [];
  return ["--n-cpu-moe", String(placement.nCpuMoe)];
}

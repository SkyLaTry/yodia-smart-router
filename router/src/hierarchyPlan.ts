/**
 * Byte-accurate fitless hierarchy (GPU → RAM → DISK).
 * Mirrors C `ye_hierarchy_plan` for router telemetry + load policy.
 */
export type HierarchyTier = {
  layersGpu: number;
  layersRam: number;
  layersDisk: number;
  fitless: boolean;
  ok: boolean;
  refuseReason?: string;
  bytesPerLayer: number;
};

export function planHierarchyTiers(opts: {
  weightBytes: number;
  vramBytes: number;
  ramBytes: number;
  diskBytes: number;
  nLayers: number;
  /** Pre-reserved VRAM (KV, mmproj, …). */
  vramReserveBytes?: number;
}): HierarchyTier {
  const n = Math.max(1, opts.nLayers);
  const bpl = Math.max(1, Math.ceil(opts.weightBytes / n));
  const VRAM_HEAD = 1024 ** 3;
  const RAM_HEAD = 4 * 1024 ** 3;
  const reserve = Math.max(0, opts.vramReserveBytes ?? 0);
  const vramBudget = Math.max(
    0,
    opts.vramBytes - VRAM_HEAD - reserve,
  );
  const ramBudget = Math.max(0, opts.ramBytes - RAM_HEAD);

  let gpu = 0;
  if (vramBudget > 0) {
    gpu = Math.min(n, Math.floor(vramBudget / bpl));
  }
  let rem = n - gpu;
  const ram = Math.min(rem, Math.floor(ramBudget / bpl));
  rem -= ram;
  const disk = rem;

  const fitless =
    opts.weightBytes > opts.ramBytes ||
    disk > 0 ||
    opts.weightBytes > opts.vramBytes + opts.ramBytes;

  let ok = true;
  let refuseReason: string | undefined;
  if (
    disk > 0 &&
    opts.diskBytes === 0 &&
    opts.weightBytes > opts.ramBytes + opts.vramBytes
  ) {
    ok = false;
    refuseReason = "no_disk_for_fitless_paging";
  }

  return {
    layersGpu: gpu,
    layersRam: ram,
    layersDisk: disk,
    fitless,
    ok,
    refuseReason,
    bytesPerLayer: bpl,
  };
}

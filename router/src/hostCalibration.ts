/**
 * Measured per-tier bandwidth for this host.
 *
 * The cost model is only as good as its constants. A vendor peak-bandwidth
 * table cannot describe a machine: it says nothing about an unlisted GPU, and
 * nothing at all about the storage tier, where the plausible range spans SATA
 * (~0.5 GiB/s) to PCIe 5.0 NVMe (~14 GiB/s). Guessing that constant to within
 * 20x decides whether a fitless model is a bad idea or an impossible one.
 *
 * So the constants are measured on the host and persisted. Storage is measured
 * directly; device bandwidth is derived from an observed decode, since
 *
 *     seconds_per_token = T_fix + active_weight_bytes / BW_device
 *
 * makes any full-residency decode a bandwidth measurement once T_fix is known
 * (`calibrateFixedCost` in ./roofline.ts).
 *
 * This is the "fit the hardware constants by profiling" step that FlexGen's
 * ablation found to be worth 2.5x at the disk tier, and that no shipping local
 * engine performs.
 */
import fs from "node:fs";
import path from "node:path";
import { ysrHome } from "./paths.js";

const GIB = 1024 ** 3;

/** Bump to invalidate stored calibrations after a methodology change. */
const CALIBRATION_VERSION = 1;

/** Re-measure after this long — hardware and thermal conditions drift. */
const MAX_AGE_DAYS = 30;

export type HostCalibration = {
  version: number;
  measuredAt: string;
  /** Identity guard: a stored device number is meaningless on another GPU. */
  gpuName?: string;
  /** Achieved GiB/s streaming device memory, derived from a decode. */
  gpuGiBs?: number;
  /** Achieved GiB/s cold sequential read from the model store. */
  diskGiBs?: number;
  /** False when the probe fell back to a buffered read and may reflect cache. */
  diskCold?: boolean;
};

export function calibrationPath(): string {
  return path.join(ysrHome(), "host-bandwidth.json");
}

export function readHostCalibration(): HostCalibration | null {
  try {
    const raw = JSON.parse(
      fs.readFileSync(calibrationPath(), "utf8"),
    ) as HostCalibration;
    if (raw.version !== CALIBRATION_VERSION) return null;
    const ageMs = Date.now() - Date.parse(raw.measuredAt);
    if (!Number.isFinite(ageMs) || ageMs > MAX_AGE_DAYS * 864e5) return null;
    return raw;
  } catch {
    return null;
  }
}

export function writeHostCalibration(
  patch: Partial<Omit<HostCalibration, "version" | "measuredAt">>,
): HostCalibration {
  const prior = readHostCalibration();
  /* A stored device number belongs to the GPU it was measured on. */
  const carry =
    prior && (!patch.gpuName || patch.gpuName === prior.gpuName) ? prior : null;
  const next: HostCalibration = {
    ...carry,
    ...patch,
    version: CALIBRATION_VERSION,
    measuredAt: new Date().toISOString(),
  };
  try {
    fs.mkdirSync(path.dirname(calibrationPath()), { recursive: true });
    fs.writeFileSync(calibrationPath(), JSON.stringify(next, null, 2));
  } catch {
    /* Calibration is an optimization; never fail a launch over it. */
  }
  return next;
}

export type DiskProbe = {
  /** Slowest sampled region, in GiB/s — the estimate of device bandwidth. */
  giBs: number;
  /**
   * True when at least one region was read from storage rather than page
   * cache. When false every sample was cached, the number describes RAM, and
   * it must not become the disk tier: the two differ by roughly 7x here.
   */
  cold: boolean;
  bytesRead: number;
  /** Every sample, ascending — the spread is what identifies a cache hit. */
  samplesGiBs: number[];
};

/**
 * Chunk size for the probe.
 *
 * Measured on an NVMe host: buffered throughput peaks near 1-8 MiB and *falls*
 * above it (8.7 GiB/s at 8 MiB, 5.5 at 64 MiB, 4.0 at 256 MiB) as the
 * destination buffer stops fitting in cache. Bigger is not faster.
 */
const PROBE_CHUNK_MIB = 4;
const PROBE_TOTAL_BYTES = 256 * 1024 * 1024;

/** Time one region. Returns GiB/s, or null if the read did not complete. */
function timeRegion(fd: number, offset: number, bytes: number): number | null {
  const chunk = PROBE_CHUNK_MIB * 1024 * 1024;
  const buf = Buffer.allocUnsafe(Math.min(chunk, bytes));
  const t0 = process.hrtime.bigint();
  let read = 0;
  while (read < bytes) {
    const n = fs.readSync(fd, buf, 0, Math.min(buf.length, bytes - read), offset + read);
    if (n <= 0) break;
    read += n;
  }
  const seconds = Number(process.hrtime.bigint() - t0) / 1e9;
  if (seconds <= 0 || read <= 0) return null;
  return read / seconds / GIB;
}

/**
 * A cached region reads several times faster than the device can deliver. When
 * the fastest sample beats the slowest by this factor, both regimes were
 * observed, which means the slow samples are genuine storage.
 */
const COLD_SPREAD_RATIO = 2.5;

/**
 * Decide what a set of per-region rates says about the device.
 *
 * Split out from the I/O so the decision is testable: reproducing a cold read
 * on a host with the file already in page cache would mean evicting tens of
 * gigabytes of cache, which is not something a test may do.
 */
export function classifyDiskSamples(rates: number[]): {
  giBs: number;
  cold: boolean;
} | null {
  const sorted = rates.filter((r) => Number.isFinite(r) && r > 0).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const slowest = sorted[0]!;
  const fastest = sorted[sorted.length - 1]!;
  return { giBs: slowest, cold: fastest / slowest >= COLD_SPREAD_RATIO };
}

/**
 * Measure storage by sampling regions spread across the file and taking the
 * slowest.
 *
 * O_DIRECT looks like the principled way to force a cold read, but it is only
 * advisory: on btrfs the same region measured 10.0 GB/s twice with
 * `iflag=direct`, i.e. served from page cache, while a different region of the
 * same file measured 1.3 GB/s. Trusting the flag records RAM bandwidth as disk
 * bandwidth — a ~7x error in the constant that governs every fitless plan.
 *
 * Sampling sidesteps the question. Cached regions read fast and uncached
 * regions read at device speed, so the minimum estimates the device and the
 * spread says whether any uncached region was actually seen.
 */
export function measureDiskBandwidth(
  file: string,
  opts?: { totalBytes?: number; samples?: number },
): DiskProbe | null {
  const samples = Math.max(2, opts?.samples ?? 8);
  const total = opts?.totalBytes ?? PROBE_TOTAL_BYTES;
  let fd: number | null = null;
  try {
    const size = fs.statSync(file).size;
    if (size < 16 * 1024 * 1024) return null;

    const per = Math.min(Math.floor(total / samples), Math.floor(size / samples));
    if (per < 1024 * 1024) return null;

    fd = fs.openSync(file, "r");
    const rates: number[] = [];
    /* Spread the samples over the whole file, skipping the warmed header. */
    const span = size - per;
    for (let i = 0; i < samples; i++) {
      const offset = Math.floor((span * i) / Math.max(1, samples - 1));
      const r = timeRegion(fd, offset, per);
      if (r !== null) rates.push(r);
    }
    const verdict = classifyDiskSamples(rates);
    if (!verdict) return null;

    return {
      giBs: verdict.giBs,
      cold: verdict.cold,
      bytesRead: per * rates.length,
      samplesGiBs: [...rates].sort((a, b) => a - b),
    };
  } catch {
    return null;
  } finally {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        /* ignore */
      }
    }
  }
}

/** Bounds outside which a derived device bandwidth is not believable. */
const GPU_GIBS_MIN = 5;
const GPU_GIBS_MAX = 8000;

/**
 * Derive achieved device bandwidth from one fully-resident decode measurement.
 *
 * Inverts `seconds_per_token = T_fix + bytes / BW`. Returns null when the
 * measurement cannot constrain BW — notably when the fixed graph cost already
 * explains the whole token, which is the regime where bandwidth is not the
 * binding constraint anyway.
 */
export function deriveGpuBandwidthGiBs(opts: {
  activeWeightBytes: number;
  secondsPerToken: number;
  fixedSeconds: number;
}): number | null {
  const streaming = opts.secondsPerToken - opts.fixedSeconds;
  if (!(streaming > 0) || !(opts.activeWeightBytes > 0)) return null;
  const giBs = opts.activeWeightBytes / streaming / GIB;
  if (!Number.isFinite(giBs)) return null;
  if (giBs < GPU_GIBS_MIN || giBs > GPU_GIBS_MAX) return null;
  return giBs;
}

/**
 * Record a decode observation as a device-bandwidth calibration.
 *
 * Returns the stored value, or null when the observation was not usable.
 */
export function recordDecodeBandwidth(opts: {
  gpuName?: string;
  activeWeightBytes: number;
  secondsPerToken: number;
  fixedSeconds: number;
}): number | null {
  const giBs = deriveGpuBandwidthGiBs(opts);
  if (giBs === null) return null;
  writeHostCalibration({ gpuName: opts.gpuName, gpuGiBs: giBs });
  return giBs;
}

/**
 * Measure storage against a real model file and persist the result.
 *
 * Only a cold read is stored. A buffered number is reported for context but
 * describes the page cache, and planning a fitless model against RAM bandwidth
 * would be wrong by roughly an order of magnitude.
 */
export function calibrateDisk(file: string): DiskProbe | null {
  const probe = measureDiskBandwidth(file);
  if (!probe) return null;
  if (probe.cold) {
    writeHostCalibration({ diskGiBs: probe.giBs, diskCold: true });
  }
  return probe;
}

/**
 * Hardware probe for load planner (CUDA / Vulkan / CPU).
 */
import { execSync } from "node:child_process";
import fs from "node:fs";
import type { HardwareSnapshot } from "./loadPlanner.js";

export type GpuBackend = "cuda" | "vulkan" | "cpu";

export type HardwareProbe = HardwareSnapshot & {
  backend: GpuBackend;
  gpuName?: string;
  vramSource?: "nvidia-smi" | "env" | "heuristic" | "device" | "none";
  diskFreeBytes?: number;
  vramFreeBytes?: number;
};

function readMeminfo(): { available: number; total: number } {
  try {
    const raw = fs.readFileSync("/proc/meminfo", "utf8");
    const avail = /MemAvailable:\s+(\d+)\s+kB/i.exec(raw);
    const total = /MemTotal:\s+(\d+)\s+kB/i.exec(raw);
    const available = avail ? Number(avail[1]) * 1024 : 16 * 1024 ** 3;
    const tot = total ? Number(total[1]) * 1024 : available;
    return { available, total: Math.max(available, tot) };
  } catch {
    /* ignore */
  }
  return { available: 16 * 1024 ** 3, total: 16 * 1024 ** 3 };
}

function readDiskFree(pathHint = "/home"): number {
  try {
    const out = execSync(`df -B1 --output=avail ${JSON.stringify(pathHint)}`, {
      encoding: "utf8",
      timeout: 3000,
      shell: "/bin/bash",
    });
    const lines = out.trim().split("\n");
    const n = Number(lines[lines.length - 1]?.trim());
    if (Number.isFinite(n) && n > 0) return n;
  } catch {
    /* ignore */
  }
  return 100 * 1024 ** 3;
}

function heuristicVram(gpuName: string): number {
  const n = gpuName.toLowerCase();
  if (/4090|a6000|6000 ada/.test(n)) return 48 * 1024 ** 3;
  if (/3090|4080|a5000/.test(n)) return 24 * 1024 ** 3;
  if (/3080|4070 ti|4070/.test(n)) return 12 * 1024 ** 3;
  if (/3070|4060 ti/.test(n)) return 8 * 1024 ** 3;
  if (/3060|4060/.test(n)) return 8 * 1024 ** 3;
  if (/1660|1650|1050/.test(n)) return 6 * 1024 ** 3;
  return 0; /* unknown — do not invent 24GB */
}

/** Floor when a discrete GPU is present but size is unknown (never treat as CPU). */
const UNKNOWN_GPU_VRAM_FLOOR = 8 * 1024 ** 3;

function ensureVramFloor(vramBytes: number): number {
  return vramBytes > 0 ? vramBytes : UNKNOWN_GPU_VRAM_FLOOR;
}

export function probeHardware(): HardwareProbe {
  return probeHardwareCached();
}

/** Force a fresh nvidia-smi read (load planning / after GPU tools). */
export function probeHardwareFresh(): HardwareProbe {
  cachedProbe = null;
  cachedProbeAt = 0;
  return probeHardwareUncached();
}

/**
 * Free VRAM fraction of total that counts as "reclaimed enough" after we just
 * killed ExactPath. Below this, a stale nvidia-smi / 3s probe cache still sees
 * the dying resident and plans `-ngl 0` (all weights in RAM ≈ 1 tok/s).
 */
export const VRAM_RECLAIM_OK_RATIO = 0.45;

/**
 * When free stays poisoned after stop, plan against this fraction of total VRAM
 * (driver/desktop reserve) so a CUDA card that can hold the GGUF does not
 * CPU-dump. Foreign VRAM holders can still OOM — prefer reclaim wait first.
 */
export const VRAM_SELF_RELOAD_CREDIT_RATIO = 0.92;

function sleepMs(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

export function vramFreeLooksReclaimed(hw: HardwareProbe): boolean {
  if (hw.cpuOnly || !(hw.vramBytes > 0)) return true;
  const free = hw.vramFreeBytes ?? 0;
  return free >= hw.vramBytes * VRAM_RECLAIM_OK_RATIO;
}

/** Credit total VRAM for self-reload planning when free stays poisoned. */
export function applyVramSelfReloadCredit(hw: HardwareProbe): HardwareProbe {
  if (hw.cpuOnly || !(hw.vramBytes > 0) || vramFreeLooksReclaimed(hw)) {
    return hw;
  }
  const credited = Math.floor(hw.vramBytes * VRAM_SELF_RELOAD_CREDIT_RATIO);
  return {
    ...hw,
    vramFreeBytes: Math.max(hw.vramFreeBytes ?? 0, credited),
  };
}

/**
 * Probe for ExactPath load planning **after** `stopEngine()`.
 *
 * CUDA free memory lags process exit; `probeHardware()` also caches ~3s, so a
 * reload that stopped a GPU-resident model often plans against free≈3 GiB and
 * emits `-ngl 0` + full `-ot *=CPU`. Wait for reclaim, then fall back to a
 * total-VRAM credit when the card is clearly ours to refill.
 */
export async function probeHardwareForExactPathLoad(opts?: {
  /** Max wait for nvidia-smi free to recover (ms). */
  timeoutMs?: number;
  /** Poll interval (ms). */
  pollMs?: number;
  /**
   * When true (default), if free stays &lt; {@link VRAM_RECLAIM_OK_RATIO} of
   * total after the wait, set `vramFreeBytes` to
   * {@link VRAM_SELF_RELOAD_CREDIT_RATIO} × total for planning.
   */
  creditTotalWhenStarved?: boolean;
}): Promise<HardwareProbe> {
  const timeoutMs = Math.max(
    0,
    Number.isFinite(opts?.timeoutMs) ? Number(opts!.timeoutMs) : 6_000,
  );
  const pollMs = Math.max(
    50,
    Number.isFinite(opts?.pollMs) ? Number(opts!.pollMs) : 200,
  );
  const credit = opts?.creditTotalWhenStarved !== false;
  const started = Date.now();
  let best = probeHardwareFresh();
  while (!vramFreeLooksReclaimed(best) && Date.now() - started < timeoutMs) {
    await sleepMs(pollMs);
    best = probeHardwareFresh();
  }
  return credit ? applyVramSelfReloadCredit(best) : best;
}

const HARDWARE_PROBE_TTL_MS = Number(
  process.env.YSR_HW_PROBE_TTL_MS || 3_000,
);
let cachedProbe: HardwareProbe | null = null;
let cachedProbeAt = 0;

function probeHardwareCached(): HardwareProbe {
  const now = Date.now();
  if (
    cachedProbe &&
    HARDWARE_PROBE_TTL_MS > 0 &&
    now - cachedProbeAt < HARDWARE_PROBE_TTL_MS
  ) {
    return cachedProbe;
  }
  cachedProbe = probeHardwareUncached();
  cachedProbeAt = now;
  return cachedProbe;
}

function probeHardwareUncached(): HardwareProbe {
  const mem = readMeminfo();
  const ramBytes = mem.available;
  const ramTotalBytes = mem.total;
  const diskBytes = readDiskFree(process.env.HOME || "/home");
  let backend: GpuBackend = "cpu";
  let vramBytes = 0;
  let vramFreeBytes: number | undefined;
  let gpuName: string | undefined;
  let cpuOnly = true;
  let vramSource: HardwareProbe["vramSource"] = "none";

  const envVram = Number(process.env.YSR_VRAM_GB || 0);
  if (envVram > 0) {
    vramBytes = envVram * 1024 ** 3;
    vramSource = "env";
    // Host inject means a GPU was already detected by Yodia — never CPU-only.
    cpuOnly = false;
    backend = "cuda";
    gpuName = (process.env.YSR_GPU_NAME || "").trim() || "Host GPU";
  }

  try {
    fs.accessSync("/usr/bin/nvidia-smi");
    const out = execSync(
      "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits",
      { encoding: "utf8", timeout: 5000 },
    ).trim();
    const line = out.split("\n")[0] || "";
    const parts = line.split(",").map((s) => s.trim());
    gpuName = parts[0];
    const mb = Number(parts[1]);
    const freeMb = Number(parts[2]);
    if (Number.isFinite(mb) && mb > 0) {
      if (vramSource !== "env") {
        vramBytes = mb * 1024 * 1024;
        vramSource = "nvidia-smi";
      }
      backend = "cuda";
      cpuOnly = false;
    } else if (gpuName) {
      // Name without size — still CUDA, floor VRAM (never cpuOnly).
      backend = "cuda";
      cpuOnly = false;
      if (vramSource !== "env" && !(vramBytes > 0)) {
        const h = heuristicVram(gpuName);
        vramBytes = h > 0 ? h : UNKNOWN_GPU_VRAM_FLOOR;
        vramSource = h > 0 ? "heuristic" : "device";
      }
    }
    if (Number.isFinite(freeMb) && freeMb > 0) {
      vramFreeBytes = freeMb * 1024 * 1024;
      if (vramSource === "env" && vramBytes > 0) {
        vramFreeBytes = Math.min(vramFreeBytes, vramBytes);
      }
    }
  } catch {
    /* try device nodes / vulkan */
  }

  // Match Yodia PcSpecs: /dev/nvidia0 means NVIDIA even when smi is broken.
  if (cpuOnly) {
    try {
      if (fs.existsSync("/dev/nvidia0")) {
        backend = "cuda";
        cpuOnly = false;
        gpuName = gpuName || "NVIDIA GPU";
        if (vramSource !== "env" && !(vramBytes > 0)) {
          vramBytes = UNKNOWN_GPU_VRAM_FLOOR;
          vramSource = "device";
        }
      }
    } catch {
      /* ignore */
    }
  }

  if (cpuOnly) {
    try {
      const out = execSync("vulkaninfo --summary", {
        encoding: "utf8",
        timeout: 8000,
      });
      const discrete = /deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_DISCRETE_GPU/.test(
        out,
      );
      const nameM = /deviceName\s*=\s*(.+)/.exec(out);
      if (discrete) {
        backend = "vulkan";
        cpuOnly = false;
        gpuName = nameM?.[1]?.trim() || "Vulkan GPU";
        if (vramSource !== "env" && vramSource !== "nvidia-smi" && !(vramBytes > 0)) {
          const h = heuristicVram(gpuName);
          if (h > 0) {
            vramBytes = h;
            vramSource = "heuristic";
          } else if (envVram > 0) {
            vramBytes = envVram * 1024 ** 3;
            vramSource = "env";
          } else {
            vramBytes = UNKNOWN_GPU_VRAM_FLOOR;
            vramSource = "heuristic";
          }
        }
      }
    } catch {
      /* try DRM */
    }
  }

  // DRM render / card — last resort before CPU-only (align with Yodia system.rs).
  if (cpuOnly) {
    try {
      if (
        fs.existsSync("/dev/dri/renderD128") ||
        fs.existsSync("/dev/dri/card0")
      ) {
        backend = "vulkan";
        cpuOnly = false;
        gpuName = gpuName || "GPU (DRI)";
        if (vramSource !== "env" && !(vramBytes > 0)) {
          vramBytes = UNKNOWN_GPU_VRAM_FLOOR;
          vramSource = "device";
        }
      }
    } catch {
      /* CPU only */
    }
  }

  if (!cpuOnly && !(vramBytes > 0)) {
    vramBytes = ensureVramFloor(vramBytes);
    if (vramSource === "none") vramSource = "device";
  }

  return {
    ramBytes,
    ramTotalBytes,
    vramBytes,
    vramFreeBytes,
    diskBytes,
    diskFreeBytes: diskBytes,
    cpuOnly,
    backend,
    gpuName,
    vramSource,
  };
}

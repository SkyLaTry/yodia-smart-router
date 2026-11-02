/**
 * SSD / file prefetch — prefer native ye_prefetch (posix_fadvise).
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { recordPrefetch } from "./quality.js";
import { ysrHome } from "./paths.js";

export type PrefetchReport = {
  path: string;
  bytes: number;
  method: "posix_fadvise" | "sequential_touch" | "orbit" | "skip";
  ok: boolean;
  detail?: string;
  ranges?: number;
};

function yePrefetchBin(): string | null {
  const env = (process.env.YSR_YE_PREFETCH || "").trim();
  if (env && fs.existsSync(env)) return env;
  const homeBin = path.join(ysrHome(), "bin", "ye_prefetch");
  if (fs.existsSync(homeBin)) return homeBin;
  const here = path.dirname(fileURLToPath(import.meta.url));
  const build = path.resolve(here, "../../../engine/build/ye_prefetch");
  if (fs.existsSync(build)) return build;
  return null;
}

/**
 * Warm the decode orbit: touch the byte ranges a token will fault, in walk
 * order. Prefetching the start of a GGUF warms embeddings — the cheapest
 * gather in the file. This warms the spilled weights instead.
 */
export function prefetchRanges(
  filePath: string,
  ranges: Array<{ offset: number; bytes: number }>,
): PrefetchReport {
  if (!filePath || !fs.existsSync(filePath) || !ranges.length) {
    return {
      path: filePath || "",
      bytes: 0,
      method: "skip",
      ok: false,
      detail: ranges.length ? "missing" : "no-ranges",
    };
  }
  try {
    const fd = fs.openSync(filePath, "r");
    try {
      const page = 4096;
      const buf = Buffer.alloc(page);
      let touched = 0;
      for (const r of ranges) {
        let left = r.bytes;
        let off = r.offset;
        while (left > 0) {
          const n = fs.readSync(fd, buf, 0, Math.min(page, left), off);
          if (n <= 0) break;
          off += n;
          left -= n;
          touched += n;
        }
      }
      recordPrefetch();
      return {
        path: filePath,
        bytes: touched,
        method: "orbit",
        ok: touched > 0,
        ranges: ranges.length,
      };
    } finally {
      fs.closeSync(fd);
    }
  } catch (err) {
    return {
      path: filePath,
      bytes: 0,
      method: "skip",
      ok: false,
      detail: err instanceof Error ? err.message : String(err),
    };
  }
}

export function prefetchModelFile(
  filePath: string,
  opts?: { maxBytes?: number },
): PrefetchReport {
  if (!filePath || !fs.existsSync(filePath)) {
    return {
      path: filePath || "",
      bytes: 0,
      method: "skip",
      ok: false,
      detail: "missing",
    };
  }
  const st = fs.statSync(filePath);
  const maxBytes = opts?.maxBytes ?? Math.min(st.size, 256 * 1024 * 1024);
  const bytes = Math.min(st.size, maxBytes);

  const bin = yePrefetchBin();
  if (bin) {
    const r = spawnSync(bin, [filePath, String(bytes)], {
      encoding: "utf8",
      timeout: 120_000,
    });
    if (r.status === 0) {
      recordPrefetch();
      return {
        path: filePath,
        bytes,
        method: "posix_fadvise",
        ok: true,
        detail: (r.stdout || "").trim(),
      };
    }
  }

  try {
    const fd = fs.openSync(filePath, "r");
    try {
      const chunk = Buffer.alloc(Math.min(bytes, 4 * 1024 * 1024));
      let left = bytes;
      let off = 0;
      while (left > 0) {
        const n = fs.readSync(fd, chunk, 0, Math.min(chunk.length, left), off);
        if (n <= 0) break;
        off += n;
        left -= n;
      }
      recordPrefetch();
      return {
        path: filePath,
        bytes: off,
        method: "sequential_touch",
        ok: true,
      };
    } finally {
      fs.closeSync(fd);
    }
  } catch (err) {
    return {
      path: filePath,
      bytes: 0,
      method: "skip",
      ok: false,
      detail: err instanceof Error ? err.message : String(err),
    };
  }
}

export type HierarchyTelemetry = {
  at: string;
  weight_bytes: number;
  fitless: boolean;
  layers_gpu: number;
  layers_ram: number;
  layers_disk: number;
  compute_mode?: string;
  hybrid?: boolean;
  pack_source?: string;
  hierarchy_tiers?: unknown;
  prefetch?: PrefetchReport;
  /** ExactPath plan fingerprint (ctx|ngl|ctk|moe|…). */
  exact_fingerprint?: string;
  moe?: {
    n_cpu_moe: number;
    experts_spilled: boolean;
    moe_cache_mib: number;
    reason: string;
  } | null;
};

export function writeHierarchyTelemetry(
  home: string,
  row: HierarchyTelemetry,
): void {
  const p = `${home}/hierarchy.json`;
  fs.mkdirSync(home, { recursive: true });
  let hist: HierarchyTelemetry[] = [];
  try {
    const raw = JSON.parse(fs.readFileSync(p, "utf8")) as {
      history?: HierarchyTelemetry[];
    };
    hist = Array.isArray(raw.history) ? raw.history : [];
  } catch {
    hist = [];
  }
  hist.push(row);
  while (hist.length > 40) hist.shift();
  fs.writeFileSync(
    p,
    JSON.stringify({ updated_at: row.at, latest: row, history: hist }, null, 2) +
      "\n",
  );
}

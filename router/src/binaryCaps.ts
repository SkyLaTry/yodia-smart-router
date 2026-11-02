/**
 * Probe managed llama-server for optional flags (moe-cache, etc.).
 * Cached per binary path so launch does not shell out every turn.
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import {
  probeLlamaBinaryAccel,
  resolveLlamaServerBinary,
} from "./paths.js";
import { withCudaLibraryPath } from "./engineLaunch.js";

export type EngineBinaryCaps = {
  binary: string;
  moeCache: boolean;
  nCpuMoe: boolean;
  overrideTensor: boolean;
  specTypes: boolean;
  kvQuant: boolean;
  probed: boolean;
};

const cache = new Map<string, EngineBinaryCaps>();

/** Run `binary --help` once and parse known flags. */
export function probeEngineBinaryCaps(
  binaryPath?: string | null,
): EngineBinaryCaps {
  const binary = binaryPath || resolveLlamaServerBinary() || "";
  if (!binary) {
    return emptyCaps("");
  }
  const hit = cache.get(binary);
  if (hit) return hit;

  const caps: EngineBinaryCaps = {
    binary,
    moeCache: false,
    nCpuMoe: false,
    overrideTensor: false,
    specTypes: false,
    kvQuant: false,
    probed: false,
  };
  if (!fs.existsSync(binary)) {
    cache.set(binary, caps);
    return caps;
  }
  try {
    const accel = probeLlamaBinaryAccel(binary);
    const env = withCudaLibraryPath(binary, accel, { ...process.env });
    const help = execFileSync(binary, ["--help"], {
      encoding: "utf8",
      timeout: 8000,
      maxBuffer: 4 * 1024 * 1024,
      env,
      cwd: path.dirname(binary),
    });
    caps.moeCache = /--moe-cache(?:-slots)?\b/i.test(help);
    caps.nCpuMoe = /--n-cpu-moe|-ncmoe/i.test(help);
    caps.overrideTensor = /--override-tensor|-ot\b/i.test(help);
    caps.specTypes = /--spec-type/i.test(help);
    caps.kvQuant = /-ctk\b|--cache-type-k/i.test(help);
    caps.probed = true;
  } catch {
    /* binary may not support --help on all builds */
  }
  cache.set(binary, caps);
  return caps;
}

export function clearBinaryCapsCache(): void {
  cache.clear();
}

function emptyCaps(binary: string): EngineBinaryCaps {
  return {
    binary,
    moeCache: false,
    nCpuMoe: false,
    overrideTensor: false,
    specTypes: false,
    kvQuant: false,
    probed: false,
  };
}

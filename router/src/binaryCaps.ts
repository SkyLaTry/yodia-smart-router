/**
 * Probe managed llama-server for optional flags and model-family capabilities.
 * Cached per binary path so launch does not shell out every turn.
 *
 * Capability notes (research / LMS 0.4.28):
 * - Flint needs llama.cpp with `llama_model_flint` + Jinja `\xHH` escapes
 *   (#30928 / #30929). LMS fixed the template parse in 0.4.28.
 * - PQ2_0 / PTQ1_0 need PrismML kernels (ggml types 142/143).
 * - Newer builds replaced `--no-mmap` with `--load-mode`.
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync, spawnSync } from "node:child_process";
import {
  probeLlamaBinaryAccel,
  resolveLlamaServerBinary,
  rankLlamaBinaries,
  llamaBinaryLibEnv,
} from "./paths.js";
import { withCudaLibraryPath } from "./engineLaunch.js";
import { llamaBinaryLooksLikePrismFork } from "./ggufCompat.js";

export type EngineBinaryCaps = {
  binary: string;
  moeCache: boolean;
  nCpuMoe: boolean;
  overrideTensor: boolean;
  specTypes: boolean;
  kvQuant: boolean;
  /** `--load-mode` present (Prism / LMS 2.28+ style). */
  loadMode: boolean;
  /** Legacy `--no-mmap` still accepted. */
  legacyNoMmap: boolean;
  /** `--chat-template-file` for sanitized Jinja overrides. */
  chatTemplateFile: boolean;
  /** Strings / symbols suggest FlintForCausalLM is linked. */
  flintArch: boolean;
  /**
   * Jinja lexer accepts `\xHH` (llama.cpp #30929). Inferred from help/strings
   * or assumed true for Prism / very new LMS builds.
   */
  jinjaHexEscapes: boolean;
  /** Path/env indicates PrismML fork (PQ2_0 / PTQ1_0). */
  prismPrivatePacking: boolean;
  probed: boolean;
};

const cache = new Map<string, EngineBinaryCaps>();

/**
 * Resolve a shell-wrapper `llama-server` (e.g. prism-llama-server) to the
 * real ELF so we can scan sibling libllama*.so for Flint / Jinja symbols.
 * LMS / managed ELF binaries pass through unchanged.
 */
export function resolveRealLlamaBinary(binPath: string): string {
  const abs = path.resolve(binPath);
  let real = abs;
  try {
    real = fs.realpathSync(abs);
  } catch {
    return abs;
  }
  try {
    const fd = fs.openSync(real, "r");
    const buf = Buffer.alloc(4);
    const n = fs.readSync(fd, buf, 0, 4, 0);
    fs.closeSync(fd);
    if (n < 2 || buf[0] !== 0x23 || buf[1] !== 0x21) {
      /* not #! — treat as ELF / binary */
      return real;
    }
  } catch {
    return real;
  }
  try {
    const text = fs.readFileSync(real, "utf8");
    const rootM = text.match(/^\s*ROOT\s*=\s*["']([^"']+)["']/m);
    if (rootM?.[1]) {
      const candidate = path.join(rootM[1], "llama-server");
      if (fs.existsSync(candidate)) return candidate;
    }
    const execQ = text.match(
      /exec\s+["']([^"']*llama-server[^"']*)["']/,
    );
    if (execQ?.[1] && fs.existsSync(execQ[1])) return execQ[1];
    const execBare = text.match(
      /exec\s+(\/[^\s"']*llama-server[^\s"']*)/,
    );
    if (execBare?.[1] && fs.existsSync(execBare[1])) return execBare[1];
  } catch {
    /* ignore */
  }
  return real;
}

/** Run `binary --help` once and parse known flags + capability hints. */
export function probeEngineBinaryCaps(
  binaryPath?: string | null,
): EngineBinaryCaps {
  const binary = binaryPath || resolveLlamaServerBinary() || "";
  if (!binary) {
    return emptyCaps("");
  }
  const hit = cache.get(binary);
  if (hit) return hit;

  const caps: EngineBinaryCaps = emptyCaps(binary);
  if (!fs.existsSync(binary)) {
    cache.set(binary, caps);
    return caps;
  }

  /* Path-based only — do not use YSR_ALLOW_PRISM_PACKING (would mark every peer). */
  caps.prismPrivatePacking = llamaBinaryLooksLikePrismFork(binary);

  try {
    const accel = probeLlamaBinaryAccel(binary);
    const env = withCudaLibraryPath(binary, accel, {
      ...process.env,
      ...llamaBinaryLibEnv(binary),
    });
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
    caps.loadMode = /--load-mode\b|-lm\b/i.test(help);
    caps.legacyNoMmap = /--no-mmap\b/i.test(help);
    caps.chatTemplateFile = /--chat-template-file\b/i.test(help);
    caps.probed = true;
  } catch {
    /* binary may not support --help on all builds */
  }

  /* Symbol / string probe for Flint + Jinja hex (best-effort, fast). */
  try {
    const realElf = resolveRealLlamaBinary(binary);
    const dirs = new Set<string>([path.dirname(realElf)]);
    try {
      dirs.add(path.dirname(fs.realpathSync(binary)));
    } catch {
      /* ignore */
    }
    const probeTargets: string[] = [realElf];
    for (const dir of dirs) {
      try {
        for (const name of fs.readdirSync(dir)) {
          if (
            /^libllama.*\.so/i.test(name) ||
            /^libmtmd.*\.so/i.test(name)
          ) {
            probeTargets.push(path.join(dir, name));
          }
        }
      } catch {
        /* ignore */
      }
    }
    /* Prefer real .so over tiny symlinks; cap work. */
    const unique = [...new Set(probeTargets)].sort(
      (a, b) => {
        try {
          return fs.statSync(b).size - fs.statSync(a).size;
        } catch {
          return 0;
        }
      },
    );
    for (const target of unique.slice(0, 8)) {
      const r = spawnSync("strings", ["-n", "8", target], {
        encoding: "utf8",
        timeout: 5000,
        maxBuffer: 8 * 1024 * 1024,
      });
      const blob = `${r.stdout || ""}${r.stderr || ""}`;
      if (/llama_model_flint|FlintForCausalLM/i.test(blob)) {
        caps.flintArch = true;
      }
      if (
        /incomplete hexadecimal escape|invalid hexadecimal escape|hexadecimal string escape/i.test(
          blob,
        )
      ) {
        caps.jinjaHexEscapes = true;
      }
    }
  } catch {
    /* strings unavailable */
  }

  /* Prism forks ship modern Jinja; recent tags also link Flint (probe confirms). */
  if (caps.prismPrivatePacking) {
    caps.jinjaHexEscapes = true;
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
    loadMode: false,
    legacyNoMmap: false,
    chatTemplateFile: false,
    flintArch: false,
    jinjaHexEscapes: false,
    prismPrivatePacking: false,
    probed: false,
  };
}

export type GgufRuntimeNeeds = {
  flintArch: boolean;
  jinjaHexEscapes: boolean;
  prismPrivatePacking: boolean;
};

/** Infer runtime needs from GGUF meta / path (model-agnostic). */
export function runtimeNeedsForGguf(opts: {
  architecture?: string | null;
  chatTemplate?: string | null;
  path?: string | null;
}): GgufRuntimeNeeds {
  const arch = (opts.architecture || "").toLowerCase();
  const p = (opts.path || "").toLowerCase();
  const tpl = opts.chatTemplate || "";
  const flintArch =
    arch.includes("flint") || /(?:^|[/\\_.-])flint(?:[/\\_.-]|$)/i.test(p);
  const jinjaHexEscapes = /\\x[0-9a-fA-F]{2}/.test(tpl);
  const prismPrivatePacking =
    /(?:^|[-_.])(pq2_0|ptq1_0)(?:[-_.]|$)/i.test(p) ||
    /(?:^|[-_.])(pq2_0|ptq1_0)(?:[-_.]|$)/i.test(arch);
  return { flintArch, jinjaHexEscapes, prismPrivatePacking };
}

/** Soft score: higher = better match for the model's needs. */
export function scoreBinaryForNeeds(
  caps: EngineBinaryCaps,
  needs: GgufRuntimeNeeds,
): number {
  let score = 0;
  if (needs.prismPrivatePacking) {
    score += caps.prismPrivatePacking ? 100 : -200;
  }
  if (needs.flintArch) {
    score += caps.flintArch ? 40 : -80;
  }
  if (needs.jinjaHexEscapes) {
    score += caps.jinjaHexEscapes ? 30 : -20; /* can sanitize if negative */
  }
  if (caps.loadMode) score += 5;
  if (caps.chatTemplateFile) score += 3;
  if (caps.probed) score += 1;
  return score;
}

/** Hard reject: binary cannot satisfy a non-negotiable model need. */
export function binaryMeetsHardNeeds(
  caps: EngineBinaryCaps,
  needs: GgufRuntimeNeeds,
): boolean {
  if (needs.prismPrivatePacking && !caps.prismPrivatePacking) return false;
  if (needs.flintArch && !caps.flintArch) return false;
  return true;
}

/**
 * Pick llama-server for this GGUF's runtime needs (Flint / Jinja \\x / Prism).
 * Falls back to {@link resolveLlamaServerBinary} when needs are empty.
 * Scans peer LMS backends when the pinned/managed binary cannot meet hard needs.
 */
export function resolveLlamaServerBinaryForNeeds(
  needs?: GgufRuntimeNeeds | null,
): string | null {
  const empty =
    !needs ||
    (!needs.flintArch && !needs.jinjaHexEscapes && !needs.prismPrivatePacking);
  if (empty) return resolveLlamaServerBinary();

  const fromEnv = (process.env.YSR_LLAMA_SERVER || "").trim();
  const forceEnv = process.env.YSR_FORCE_LLAMA_SERVER === "1";

  let preferGpu = true;
  try {
    const mode = (process.env.YSR_COMPUTE_MODE || "auto").trim().toLowerCase();
    preferGpu =
      process.env.YSR_YE_CPU_ONLY !== "1" &&
      mode !== "cpu" &&
      process.env.YSR_PREFER_GPU !== "0";
  } catch {
    preferGpu = true;
  }

  if (fromEnv && fs.existsSync(fromEnv)) {
    const envCaps = probeEngineBinaryCaps(fromEnv);
    if (forceEnv || binaryMeetsHardNeeds(envCaps, needs!)) {
      return fromEnv;
    }
  }

  /* Always force peer scan when hard needs may miss on managed-only set. */
  const forcePeers =
    needs!.flintArch || needs!.prismPrivatePacking || needs!.jinjaHexEscapes;
  const ranked = rankLlamaBinaries({
    preferGpu,
    forcePeerBackends: forcePeers,
  });

  let best: { path: string; total: number } | null = null;
  for (const r of ranked) {
    const caps = probeEngineBinaryCaps(r.path);
    if (!binaryMeetsHardNeeds(caps, needs!)) continue;
    const total = r.score + scoreBinaryForNeeds(caps, needs!);
    if (!best || total > best.total) {
      best = { path: r.path, total };
    }
  }
  if (best) return best.path;

  /* Soft fallback: best score even if hard needs miss (caller may sanitize). */
  let soft: { path: string; total: number } | null = null;
  for (const r of ranked) {
    const caps = probeEngineBinaryCaps(r.path);
    const total = r.score + scoreBinaryForNeeds(caps, needs!);
    if (!soft || total > soft.total) soft = { path: r.path, total };
  }
  return soft?.path || fromEnv || resolveLlamaServerBinary();
}

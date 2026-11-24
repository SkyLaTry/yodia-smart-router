/**
 * Resolve ExactPath llama-server with GPU awareness.
 * CPU-only ye-llama-server must not win over LMS CUDA/Vulkan when a GPU exists.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";

export function ysrHome(): string {
  return (
    process.env.YSR_HOME ||
    path.join(os.homedir(), ".yodia-smart-router")
  );
}

export function modelsDir(): string {
  return process.env.YSR_ENGINE_CACHE || path.join(ysrHome(), "models");
}

export function catalogPath(): string {
  return path.join(modelsDir(), "catalog.json");
}

export function enginePort(): number {
  return Number(process.env.YSR_ENGINE_PORT || 18766);
}

/**
 * ExactPath ↔ router transport. Default UNIX socket — process firewalls that
 * DROP Node/curl → 127.0.0.1:port (OpenSnitch, sandboxes) do not see UDS the
 * same way. Force TCP with YSR_ENGINE_TCP=1 (debug / legacy only).
 */
export function engineUseUnixSocket(): boolean {
  if (process.platform === "win32") return false;
  if (process.env.YSR_ENGINE_TCP === "1") return false;
  if (process.env.YSR_ENGINE_SOCK === "0") return false;
  return true;
}

export function engineSocketPath(): string {
  const env = (process.env.YSR_ENGINE_SOCK_PATH || "").trim();
  if (env) return env;
  return path.join(ysrHome(), "engine.sock");
}

/** llama-server --host value (UDS path or 127.0.0.1). */
export function engineListenHost(): string {
  return engineUseUnixSocket() ? engineSocketPath() : "127.0.0.1";
}

/**
 * Logical OpenAI base URL for status / upstream records.
 * When UDS is on, clients still use this host:port string — the router rewrites
 * fetches onto `engineSocketPath()` (Yodia never talks to ExactPath directly).
 */
export function engineBaseUrl(): string {
  return `http://127.0.0.1:${enginePort()}/v1`;
}

/** True when url targets this router's ExactPath listener. */
export function isExactPathEngineUrl(url: string): boolean {
  try {
    const u = new URL(url);
    const port = u.port || (u.protocol === "https:" ? "443" : "80");
    return (
      (u.hostname === "127.0.0.1" || u.hostname === "localhost") &&
      Number(port) === enginePort()
    );
  } catch {
    return false;
  }
}

export function ensureYsrDirs(): void {
  fs.mkdirSync(modelsDir(), { recursive: true });
  fs.mkdirSync(path.join(ysrHome(), "hitl"), { recursive: true });
  fs.mkdirSync(path.join(ysrHome(), "bin"), { recursive: true });
  fs.mkdirSync(path.join(ysrHome(), "logs"), { recursive: true });
}

/**
 * Harness tool-loop floor (keep in sync with `contextPlan.HARNESS_CTX_FLOOR`).
 * Stale debug `YSR_CTX_CAP` below this pins ExactPath at 8k and fails Yodia EVO warm.
 */
const ROUTER_ENV_HARNESS_CTX_FLOOR = 65_536;

/**
 * Drop `YSR_CTX_CAP` when it is below the harness floor (common leftover from
 * speed benches). Returns true when process.env and/or router.env were healed.
 */
export function healStaleYsrCtxCap(opts?: {
  env?: NodeJS.ProcessEnv;
  routerEnvPath?: string;
  floor?: number;
}): boolean {
  const env = opts?.env ?? process.env;
  const floor = opts?.floor ?? ROUTER_ENV_HARNESS_CTX_FLOOR;
  let healed = false;
  const raw = Number(env.YSR_CTX_CAP || 0);
  if (Number.isFinite(raw) && raw > 0 && raw < floor) {
    delete env.YSR_CTX_CAP;
    healed = true;
  }
  const fp = opts?.routerEnvPath ?? path.join(ysrHome(), "router.env");
  if (!fs.existsSync(fp)) return healed;
  let text: string;
  try {
    text = fs.readFileSync(fp, "utf8");
  } catch {
    return healed;
  }
  const lines = text.split("\n");
  let changed = false;
  const next = lines.map((line) => {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) return line;
    const eq = trimmed.indexOf("=");
    if (eq <= 0) return line;
    const key = trimmed.slice(0, eq).trim();
    if (key !== "YSR_CTX_CAP") return line;
    let val = trimmed.slice(eq + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    const n = Number(val);
    if (!(Number.isFinite(n) && n > 0 && n < floor)) return line;
    changed = true;
    return `# ${trimmed}  # healed: sub-harness-floor YSR_CTX_CAP breaks ExactPath ≥${floor}`;
  });
  if (changed) {
    try {
      fs.writeFileSync(fp, next.join("\n"), "utf8");
      healed = true;
    } catch {
      /* best-effort */
    }
  }
  return healed;
}

/** Load `~/.yodia-smart-router/router.env` (KEY=value) without overriding set env. */
export function loadYsrRouterEnv(): void {
  const fp = path.join(ysrHome(), "router.env");
  // Heal before applying so a leftover YSR_CTX_CAP=8192 never enters process.env.
  healStaleYsrCtxCap({ routerEnvPath: fp });
  if (!fs.existsSync(fp)) return;
  for (const line of fs.readFileSync(fp, "utf8").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq <= 0) continue;
    const key = trimmed.slice(0, eq).trim();
    if (!key || process.env[key] !== undefined) continue;
    let val = trimmed.slice(eq + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    if (key === "YSR_CTX_CAP") {
      const n = Number(val);
      if (Number.isFinite(n) && n > 0 && n < ROUTER_ENV_HARNESS_CTX_FLOOR) {
        continue;
      }
    }
    process.env[key] = val;
  }
  // Shell-exported stale caps still win over router.env — drop those too.
  healStaleYsrCtxCap({ routerEnvPath: fp });
}

export type LlamaAccel = "cuda" | "vulkan" | "cpu" | "unknown";

export type LlamaBinaryInfo = {
  path: string;
  accel: LlamaAccel;
  yeHook: boolean;
  score: number;
};

function pathHintAccel(p: string): LlamaAccel {
  const s = p.toLowerCase();
  if (/cuda|nvidia|cu12|cu11/.test(s)) return "cuda";
  if (/vulkan|vk/.test(s)) return "vulkan";
  return "unknown";
}

/** Infer GPU libs beside a thin LMS-style launcher. */
export function probeLlamaBinaryAccel(binPath: string): LlamaAccel {
  /* Symlinks under $YSR_HOME/bin → engine/release must resolve first —
   * otherwise we scan the empty bin/ dir and mislabel CUDA packs as cpu. */
  const real = realBinaryPath(binPath);
  const hint = pathHintAccel(real);
  if (hint !== "unknown") return hint;
  const linkHint = pathHintAccel(binPath);
  if (linkHint !== "unknown") return linkHint;
  const dir = path.dirname(real);
  const linkDir = path.dirname(path.resolve(binPath));
  const libDir = path.join(dir, "ye-llama-lib");
  const scan = [dir, libDir];
  if (linkDir !== dir) scan.push(linkDir);
  /* launcher script → real bin */
  try {
    const txt = fs.readFileSync(real, "utf8");
    if (txt.startsWith("#!") && /ye-llama-lib/.test(txt)) {
      scan.push(path.join(dir, "ye-llama-lib"));
    }
  } catch {
    /* binary */
  }
  for (const d of scan) {
    if (!fs.existsSync(d)) continue;
    let names: string[] = [];
    try {
      names = fs.readdirSync(d);
    } catch {
      continue;
    }
    if (names.some((n) => /ggml-cuda|cudart|cublas/i.test(n))) return "cuda";
    if (names.some((n) => /ggml-vulkan|vulkan/i.test(n))) return "vulkan";
    if (names.some((n) => /ggml-cpu/i.test(n)) && !names.some((n) => /ggml-cuda|ggml-vulkan/i.test(n)))
      return "cpu";
  }
  try {
    const r = spawnSync("ldd", [real], { encoding: "utf8", timeout: 3000 });
    const ldd = `${r.stdout || ""}${r.stderr || ""}`;
    if (/cuda|libcudart|cublas/i.test(ldd)) return "cuda";
    if (/vulkan|libvulkan/i.test(ldd)) return "vulkan";
  } catch {
    /* ignore */
  }
  return "cpu";
}

function accelScore(a: LlamaAccel, preferGpu: boolean): number {
  if (!preferGpu) {
    if (a === "cpu") return 50;
    return 10;
  }
  if (a === "cuda") return 100;
  if (a === "vulkan") return 80;
  if (a === "unknown") return 40;
  return 20; /* cpu last when GPU present */
}

function collectCandidates(opts?: { forcePeerBackends?: boolean }): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const add = (p: string | null | undefined) => {
    if (!p || !fs.existsSync(p)) return;
    const abs = path.resolve(p);
    if (seen.has(abs)) return;
    seen.add(abs);
    out.push(abs);
  };
  const exe = process.platform === "win32" ? ".exe" : "";
  const yeBinName = `ye-llama-server${exe}`;
  const binName = `llama-server${exe}`;
  const prismBinName = `prism-llama-server${exe}`;

  add((process.env.YSR_LLAMA_SERVER || "").trim() || null);

  /* Published ExactPath pack (ysr engine update / CDN) — prefer over stale managed. */
  add(path.join(ysrHome(), "engine", "release", binName));

  add(path.join(ysrHome(), "bin", yeBinName));
  add(path.join(ysrHome(), "bin", prismBinName));
  add(path.join(ysrHome(), "bin", binName));

  const pathEnv = process.env.PATH || "";
  for (const dir of pathEnv.split(path.delimiter)) {
    add(path.join(dir, yeBinName));
    add(path.join(dir, prismBinName));
    add(path.join(dir, binName));
  }

  const home = os.homedir();
  /*
   * Other apps' inference binaries are a last-resort fallback, never a runtime
   * we integrate into. When our managed engine is installed we do not even
   * look at them — YSR_PEER_BACKEND=1 opts back in for debugging.
   * forcePeerBackends: model needs (Flint / Jinja hex / Prism pack) that the
   * managed binary cannot meet — scan LMS backends for a capable fork.
   */
  const managedBin = path.join(ysrHome(), "bin", binName);
  /* When the managed symlink exists but is not runnable (common: points at LMS
   * CUDA12 while runnable-check used the empty link dir), still scan peers so
   * we do not fall through to Yodia Vulkan-only. */
  const managedOk =
    fs.existsSync(managedBin) && llamaBinaryRunnable(managedBin);
  const wantPeerBackends =
    Boolean(opts?.forcePeerBackends) ||
    process.env.YSR_PEER_BACKEND === "1" ||
    (process.env.YSR_PEER_BACKEND !== "0" && !managedOk);
  const lmsRoot = path.join(home, ".lmstudio", "extensions", "backends");
  if (wantPeerBackends && fs.existsSync(lmsRoot)) {
    for (const name of fs.readdirSync(lmsRoot)) {
      add(path.join(lmsRoot, name, binName));
    }
  }

  if (wantPeerBackends) {
    add(
      path.join(
        home,
        ".cache",
        "lemonade",
        "bin",
        "llamacpp",
        "vulkan",
        binName,
      ),
    );
  }

  for (const root of [
    path.join(home, ".local", "share", "com.yodiav2.desktop", "bin"),
    path.join(ysrHome(), "bin"),
  ]) {
    if (!fs.existsSync(root)) continue;
    walkFind(root, yeBinName, out, seen, 4);
    walkFind(root, binName, out, seen, 4);
  }

  return out;
}

function realBinaryPath(binPath: string): string {
  try {
    return fs.realpathSync(binPath);
  } catch {
    return path.resolve(binPath);
  }
}

/**
 * Build LD_LIBRARY_PATH for a candidate llama-server.
 * Always prefer the binary's own directory first. Strip other llama.cpp /
 * LM Studio backend dirs from the ambient path so a polluted shell
 * (e.g. leftover CUDA LMS probe) cannot break Vulkan/managed ExactPath.
 */
export function llamaBinaryLibEnv(binPath: string): NodeJS.ProcessEnv {
  const real = realBinaryPath(binPath);
  const dirs: string[] = [path.dirname(real)];
  if (path.dirname(binPath) !== path.dirname(real)) {
    dirs.push(path.dirname(binPath));
  }
  const accel = probeLlamaBinaryAccel(real);
  if (accel === "cuda" || /cuda/i.test(real) || /cuda/i.test(binPath)) {
    try {
      const home = os.homedir();
      const vendorName = /cuda12/i.test(real)
        ? "linux-llama-cuda12-vendor-v1"
        : "linux-llama-cuda-vendor-v1";
      const vendor = path.join(
        home,
        ".lmstudio",
        "extensions",
        "backends",
        "vendor",
        vendorName,
      );
      if (fs.existsSync(vendor)) dirs.push(vendor);
      else if (/cuda12/i.test(real)) {
        const v11 = path.join(
          home,
          ".lmstudio",
          "extensions",
          "backends",
          "vendor",
          "linux-llama-cuda-vendor-v1",
        );
        if (fs.existsSync(v11)) dirs.push(v11);
      } else if (/cuda/i.test(real)) {
        const v12 = path.join(
          home,
          ".lmstudio",
          "extensions",
          "backends",
          "vendor",
          "linux-llama-cuda12-vendor-v1",
        );
        if (fs.existsSync(v12)) dirs.push(v12);
      }
    } catch {
      /* ignore */
    }
  }
  const prev = (process.env.LD_LIBRARY_PATH || "")
    .split(":")
    .filter(
      (p) =>
        p &&
        !/[/\\]llama\.cpp[^/\\]*[/\\]/i.test(p) &&
        !/[/\\]lmstudio[/\\]extensions[/\\]backends[/\\]/i.test(p) &&
        !dirs.includes(p),
    );
  return {
    ...process.env,
    LD_LIBRARY_PATH: [...dirs, ...prev].join(":"),
  };
}

/** True if the binary can at least start (no missing .so). */
export function llamaBinaryRunnable(binPath: string): boolean {
  /* Symlinks like ~/.yodia-smart-router/bin/llama-server → LMS cuda12 must
   * resolve realpath for vendor dir + LD_LIBRARY_PATH, or --version fails and
   * ranking falls through to Yodia's Vulkan install. */
  const real = realBinaryPath(binPath);
  const env = llamaBinaryLibEnv(binPath);

  try {
    const r = spawnSync("ldd", [binPath], {
      encoding: "utf8",
      timeout: 3000,
      env,
    });
    const out = `${r.stdout || ""}${r.stderr || ""}`;
    /* With vendor path, cudart should resolve; still skip if other .so missing */
    if (/not found/i.test(out) && !/libcudart|libcublas/i.test(out)) {
      /* cudart not found without env is OK — we inject vendor at spawn */
    } else if (/not found/i.test(out)) {
      /* check if only cuda libs missing and vendor exists */
      const missing = [...out.matchAll(/(\S+)\s+=>\s+not found/gi)].map(
        (m) => m[1] || "",
      );
      const onlyCuda = missing.every((n) => /cudart|cublas|cuda/i.test(n));
      if (!onlyCuda) return false;
    }
  } catch {
    /* static or non-ELF launcher — try --version */
  }
  try {
    const r = spawnSync(binPath, ["--version"], {
      encoding: "utf8",
      timeout: 8000,
      cwd: path.dirname(real),
      env,
    });
    const txt = `${r.stdout || ""}${r.stderr || ""}`;
    if (r.status === 0) return true;
    if (/version|llama/i.test(txt) && r.status !== 127) return true;
    if (r.status === 127) return false;
    return !/error while loading shared libraries/i.test(txt);
  } catch {
    return false;
  }
}

/**
 * Enough to clear the best LM Studio backend (~170) from a bare CUDA score
 * (~140), while still leaving accel class dominant — a CPU-only managed build
 * must not outrank a CUDA backend when a GPU is present.
 */
const MANAGED_ENGINE_BONUS = 60;
/** CDN ExactPath pack under `$YSR_HOME/engine/release` outranks scavenged peers. */
const RELEASE_ENGINE_BONUS = 90;

/** Installed by us under `$YSR_HOME/bin`, rather than borrowed from an app.
 *  Symlinks that point outside `$YSR_HOME` (e.g. LMS CUDA) are peers — not managed. */
export function isManagedEngineBinary(binPath: string): boolean {
  const managedDir = path.resolve(path.join(ysrHome(), "bin"));
  const resolved = path.resolve(binPath);
  if (!resolved.startsWith(`${managedDir}${path.sep}`)) return false;
  try {
    const real = fs.realpathSync(resolved);
    const home = path.resolve(ysrHome());
    if (!real.startsWith(`${home}${path.sep}`) && real !== home) return false;
  } catch {
    return false;
  }
  return true;
}

/** True when the real binary lives in the CDN/engine-release install dir. */
export function isReleaseEngineBinary(binPath: string): boolean {
  const releaseDir = path.resolve(path.join(ysrHome(), "engine", "release"));
  try {
    const real = fs.realpathSync(binPath);
    return real === releaseDir || real.startsWith(`${releaseDir}${path.sep}`);
  } catch {
    const resolved = path.resolve(binPath);
    return (
      resolved === releaseDir || resolved.startsWith(`${releaseDir}${path.sep}`)
    );
  }
}

export function rankLlamaBinaries(opts?: {
  preferGpu?: boolean;
  forceYe?: boolean;
  /** Include LMS/peer backends even when managed llama-server is runnable. */
  forcePeerBackends?: boolean;
}): LlamaBinaryInfo[] {
  const preferGpu = opts?.preferGpu !== false;
  const forceYe = Boolean(opts?.forceYe || process.env.YSR_FORCE_YE === "1");
  const yeEnable =
    process.env.YSR_YE_ENABLE === "1" || process.env.GGML_YE_ESTIMATE === "1";

  const ranked: LlamaBinaryInfo[] = [];
  for (const p of collectCandidates({
    forcePeerBackends: opts?.forcePeerBackends,
  })) {
    if (!llamaBinaryRunnable(p)) continue;
    const real = realBinaryPath(p);
    const accel = probeLlamaBinaryAccel(real);
    const yeHook = /ye-llama/i.test(real) || path.basename(real).startsWith("ye-");
    let score = accelScore(accel, preferGpu && !forceYe);
    if (yeHook) {
      if (forceYe || yeEnable) score += 80;
      else if (!preferGpu || accel !== "cpu") score += 15;
      else score -= 30;
    }
    /* Prefer CUDA over Vulkan when both runnable (RTX decode gap is large). */
    if (accel === "cuda") score += 40;
    /*
     * An engine we built and installed ourselves outranks a backend scavenged
     * from another app. Without this the version bonus below — which only
     * matches LM Studio's `avx2-X.Y.Z` path naming — makes a shipped backend
     * unbeatable by any self-built binary, however new. Current upstream
     * measured +7.2% over LM Studio 2.28.2 on identical flags, so losing that
     * race is a real throughput loss. ye- builds keep their own handling.
     */
    if (isReleaseEngineBinary(p)) score += RELEASE_ENGINE_BONUS;
    else if (!yeHook && isManagedEngineBinary(p)) score += MANAGED_ENGINE_BONUS;
    /* Prefer newer LMS CUDA12 builds (2.28+). Score the real path (symlink targets). */
    const verM = /avx2-(\d+)\.(\d+)\.(\d+)/.exec(real);
    if (verM) {
      const ver =
        Number(verM[1]) * 1_000_000 +
        Number(verM[2]) * 1_000 +
        Number(verM[3]);
      score += Math.min(30, ver / 100_000);
    }
    if (/cuda12/i.test(real)) score += 10;
    if (/vulkan|lemonade/i.test(real) && preferGpu) score += 2;
    try {
      score += Math.min(10, fs.statSync(real).size / (1024 * 1024));
    } catch {
      /* ignore */
    }
    ranked.push({ path: p, accel, yeHook, score });
  }
  ranked.sort((a, b) => b.score - a.score);
  return ranked;
}

/** Resolve a llama-server binary usable without LMS/Ollama apps. */
export function resolveLlamaServerBinary(): string | null {
  const fromEnv = (process.env.YSR_LLAMA_SERVER || "").trim();
  if (fromEnv && fs.existsSync(fromEnv)) return fromEnv;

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

  const ranked = rankLlamaBinaries({ preferGpu });
  return ranked[0]?.path || null;
}

export function describeResolvedLlamaBinary(): LlamaBinaryInfo | null {
  const p = resolveLlamaServerBinary();
  if (!p) return null;
  const ranked = rankLlamaBinaries({ preferGpu: true });
  return ranked.find((r) => r.path === p) || {
    path: p,
    accel: probeLlamaBinaryAccel(p),
    yeHook: /ye-llama/i.test(p),
    score: 0,
  };
}

export function readHookStats(): {
  calls: number;
  accepts: number;
  rejects: number;
  sketch_builds?: number;
  mode?: number;
  accept_rate: number;
} | null {
  try {
    const fp = path.join(ysrHome(), "hook_stats.json");
    if (!fs.existsSync(fp)) return null;
    const j = JSON.parse(fs.readFileSync(fp, "utf8")) as {
      calls?: number;
      accepts?: number;
      rejects?: number;
      sketch_builds?: number;
      mode?: number;
      accept_rate?: number;
    };
    const calls = Number(j.calls || 0);
    const accepts = Number(j.accepts || 0);
    return {
      calls,
      accepts,
      rejects: Number(j.rejects || 0),
      sketch_builds: j.sketch_builds,
      mode: j.mode,
      accept_rate:
        typeof j.accept_rate === "number"
          ? j.accept_rate
          : calls
            ? accepts / calls
            : 0,
    };
  } catch {
    return null;
  }
}

function walkFind(
  dir: string,
  name: string,
  out: string[],
  seen: Set<string>,
  depth: number,
): void {
  if (depth < 0) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    const p = path.join(dir, e.name);
    if (e.isFile() && e.name === name) {
      const abs = path.resolve(p);
      if (!seen.has(abs)) {
        seen.add(abs);
        out.push(abs);
      }
    } else if (e.isDirectory() && !e.name.startsWith(".")) {
      walkFind(p, name, out, seen, depth - 1);
    }
  }
}

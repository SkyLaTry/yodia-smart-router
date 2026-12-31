import {
  execFileSync,
  execSync,
  spawn,
  type ChildProcess,
} from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import {
  engineBaseUrl,
  engineListenHost,
  enginePort,
  engineSocketPath,
  engineUseUnixSocket,
  ensureYsrDirs,
  probeLlamaBinaryAccel,
  llamaBinaryLibEnv,
  resolveLlamaServerBinary as resolveLlamaServerBinaryDefault,
  ysrHome,
} from "./paths.js";
import {
  engineHttpOk,
  engineHttpRequest,
  engineListenerPresent,
  unlinkEngineSocket,
} from "./engineHttp.js";
import {
  findCatalogModel,
  normalizeCatalogId,
  refreshCatalogModelMeta,
  resolveCatalogModel,
  type CatalogModel,
} from "./catalog.js";
import { adoptPeerModelIntoOwnedCache } from "./modelOwnCache.js";
import { planHierarchyTiers } from "./hierarchyPlan.js";
import {
  probeHardware,
  probeHardwareForExactPathLoad,
} from "./hardware.js";
import { resolveDraftModel } from "./draft.js";
import {
  prefetchModelFile,
  prefetchRanges,
  writeHierarchyTelemetry,
} from "./prefetch.js";
import { orbitRanges } from "./orbit.js";
import {
  profileModelEstimatePath,
  readEngineProfile,
} from "./engineProfile.js";
import { recordFitlessLoad } from "./quality.js";
import {
  ggufLooksGlm47StyleTools,
  ggufLooksReasoning,
  readGgufMeta,
} from "./gguf.js";
import {
  fatalEngineLoadErrorFromLog,
  inspectGgufPathRuntimeCompat,
  llamaBinarySupportsPrismPrivatePacking,
} from "./ggufCompat.js";
import {
  binaryTooOldForArch,
  engineAutoUpdateEnabled,
  ensureEngineFromRelease,
  isUnknownArchitectureLoadError,
} from "./engineRelease.js";
import { maybeWriteSanitizedChatTemplate } from "./chatTemplateCompat.js";
import {
  probeEngineBinaryCaps,
  resolveLlamaServerBinaryForNeeds,
  runtimeNeedsForGguf,
} from "./binaryCaps.js";
import { describePlacement } from "./placement.js";
import {
  buildContextStepDownLadder,
  HARNESS_CTX_FLOOR,
  PHYSICAL_CTX_FLOOR,
  shouldReloadEngineForContext,
} from "./contextPlan.js";
import { findSiblingMmproj } from "./lmsImport.js";
import {
  appendEngineSpeedArgs,
  draftFamilyCompatible,
  withCudaLibraryPath,
} from "./engineLaunch.js";
import { resolveYeGate } from "./profileGate.js";
import { planExactPath } from "./exactPathPlan.js";

export type EngineStatus = {
  running: boolean;
  port: number;
  baseUrl: string;
  modelId: string | null;
  modelPath: string | null;
  pid: number | null;
  binary: string | null;
  binaryAccel?: string | null;
  fitless?: boolean;
  contextSize?: number;
  nGpuLayers?: number;
  nLayers?: number;
  flashAttn?: boolean;
  speculative?: boolean;
  draftModel?: string | null;
  mmprojPath?: string | null;
  hardware?: {
    backend: string;
    gpuName?: string;
    vramBytes: number;
    ramBytes: number;
    vramSource?: string;
  };
  warmed?: boolean;
  /**
   * `running` when llama-server answers; `idle` when no resident (normal after
   * idle unload). Not an error by itself — chat/load warms ExactPath again.
   */
  phase?: "running" | "idle";
  error?: string;
};

type PersistedEngine = {
  pid: number;
  modelId: string;
  modelPath: string;
  binary: string;
  port: number;
  contextSize?: number;
  nGpuLayers?: number;
  nLayers?: number;
  fitless?: boolean;
  /** Whether ExactPath launched with `-fa on` (survive adopt / CLI handoff). */
  flashAttn?: boolean;
  /** Whether ExactPath launched with `--spec-type` / `-md`. */
  speculative?: boolean;
  draftModel?: string | null;
  /** Absolute --mmproj path when vision projector was attached. */
  mmprojPath?: string | null;
  /** Unix ms — last chat/completion that used the engine (idle TTL anchor). */
  lastActivityAt?: number;
};

/** Parse llama-server argv for status fields when engine.json predates them. */
export function inferLaunchFlagsFromArgv(argv: string[]): {
  flashAttn: boolean;
  speculative: boolean;
  draftModel: string | null;
  mmprojPath: string | null;
  modelPath: string | null;
} {
  let flashAttn = false;
  let speculative = false;
  let draftModel: string | null = null;
  let mmprojPath: string | null = null;
  let modelPath: string | null = null;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if ((a === "-m" || a === "--model") && argv[i + 1]) {
      modelPath = argv[i + 1];
      continue;
    }
    if (a === "-fa" || a === "--flash-attn") {
      const v = (argv[i + 1] || "").toLowerCase();
      flashAttn = v === "" || v === "on" || v === "1" || v === "true";
      if (v.startsWith("-")) flashAttn = true;
      continue;
    }
    if (a === "--mmproj" && argv[i + 1]) {
      mmprojPath = argv[i + 1];
      continue;
    }
    if (a === "--spec-type" && argv[i + 1] && argv[i + 1] !== "none") {
      speculative = true;
      continue;
    }
    if ((a === "-md" || a === "--model-draft") && argv[i + 1]) {
      speculative = true;
      draftModel = argv[i + 1];
    }
  }
  return { flashAttn, speculative, draftModel, mmprojPath, modelPath };
}


/**
 * Multimodal projector for ExactPath. Default ON when catalog/sibling exists
 * (VRAM reserved in ExactPath plan). Set YSR_VISION=0 to force text-only.
 * Legacy YSR_VISION=1 is still honored (same as default when a projector exists).
 */
export function resolveEngineMmprojPath(
  model: CatalogModel | null,
  modelPath: string,
): string {
  if ((process.env.YSR_VISION || "").trim() === "0") return "";
  const cand =
    (model?.mmproj_path || "").trim() || findSiblingMmproj(modelPath) || "";
  if (!cand || !fs.existsSync(cand)) return "";
  return path.resolve(cand);
}

function readProcArgv(pid: number): string[] | null {
  try {
    const raw = fs.readFileSync(`/proc/${pid}/cmdline`, "utf8");
    const parts = raw.split("\0").filter(Boolean);
    return parts.length ? parts : null;
  } catch {
    return null;
  }
}

/** Restore flashAttn / speculative / mmproj after adopt (persisted, else live argv). */
export function restoreLaunchFlagsFromPersist(
  persisted: Pick<
    PersistedEngine,
    "pid" | "flashAttn" | "speculative" | "draftModel" | "nLayers" | "mmprojPath"
  >,
): {
  flashAttn: boolean;
  speculative: boolean;
  draftModel: string | null;
  nLayers: number | null;
  mmprojPath: string | null;
} {
  const hasFa = typeof persisted.flashAttn === "boolean";
  const hasSpec = typeof persisted.speculative === "boolean";
  const hasMm =
    typeof persisted.mmprojPath === "string" || persisted.mmprojPath === null;
  const argv = readProcArgv(persisted.pid);
  const inferred = argv ? inferLaunchFlagsFromArgv(argv) : null;
  if (hasFa && hasSpec && hasMm) {
    return {
      flashAttn: persisted.flashAttn!,
      speculative: persisted.speculative!,
      draftModel: persisted.draftModel ?? null,
      nLayers: persisted.nLayers ?? null,
      mmprojPath: persisted.mmprojPath ?? null,
    };
  }
  return {
    flashAttn: hasFa ? persisted.flashAttn! : (inferred?.flashAttn ?? false),
    speculative: hasSpec
      ? persisted.speculative!
      : (inferred?.speculative ?? false),
    draftModel:
      persisted.draftModel !== undefined
        ? persisted.draftModel
        : (inferred?.draftModel ?? null),
    nLayers: persisted.nLayers ?? null,
    mmprojPath: hasMm
      ? persisted.mmprojPath ?? null
      : (inferred?.mmprojPath ?? null),
  };
}

type EngineState = {
  proc: ChildProcess | null;
  modelId: string | null;
  modelPath: string | null;
  binary: string | null;
  contextSize: number | null;
  nGpuLayers: number | null;
  nLayers: number | null;
  flashAttn: boolean;
  fitless: boolean;
  warmed: boolean;
  speculative: boolean;
  draftModel: string | null;
  mmprojPath: string | null;
};

const state: EngineState = {
  proc: null,
  modelId: null,
  modelPath: null,
  binary: null,
  contextSize: null,
  nGpuLayers: null,
  nLayers: null,
  flashAttn: false,
  fitless: false,
  warmed: false,
  speculative: false,
  draftModel: null,
  mmprojPath: null,
};

/** Clear in-memory resident fields (idle unload, crash exit, manual stop). */
function clearResidentState(): void {
  state.proc = null;
  state.modelId = null;
  state.modelPath = null;
  state.binary = null;
  state.contextSize = null;
  state.nGpuLayers = null;
  state.nLayers = null;
  state.flashAttn = false;
  state.fitless = false;
  state.warmed = false;
  state.speculative = false;
  state.draftModel = null;
  state.mmprojPath = null;
}

function statePath(): string {
  return path.join(ysrHome(), "engine.json");
}

function writePersisted(p: PersistedEngine | null): void {
  ensureYsrDirs();
  const fp = statePath();
  if (!p) {
    try {
      fs.unlinkSync(fp);
    } catch {
      /* ignore */
    }
    return;
  }
  fs.writeFileSync(fp, JSON.stringify(p, null, 2) + "\n");
}

function readPersisted(): PersistedEngine | null {
  try {
    const raw = JSON.parse(fs.readFileSync(statePath(), "utf8")) as PersistedEngine;
    if (!raw || typeof raw.pid !== "number") return null;
    return raw;
  } catch {
    return null;
  }
}

/** Last engine activity persisted across router restarts (idle TTL). */
export function readPersistedEngineActivity(): number | null {
  const t = readPersisted()?.lastActivityAt;
  return typeof t === "number" && t > 0 ? t : null;
}

export function touchPersistedEngineActivity(atMs = Date.now()): void {
  const persisted = readPersisted();
  if (!persisted) return;
  writePersisted({ ...persisted, lastActivityAt: atMs });
}

function pidAlive(pid: number): boolean {
  if (!Number.isFinite(pid) || pid <= 0) return false;
  try {
    /* Zombies still answer kill(0) but cannot serve HTTP — treat as dead. */
    const stat = fs.readFileSync(`/proc/${pid}/stat`, "utf8");
    const close = stat.indexOf(")");
    const state = close >= 0 ? stat.slice(close + 2, close + 3) : "";
    if (state === "Z") return false;
  } catch {
    /* non-Linux or gone — fall through to kill(0) */
  }
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function waitChildExit(
  child: ChildProcess,
  timeoutMs: number,
): Promise<boolean> {
  if (child.exitCode !== null || child.signalCode) return Promise.resolve(true);
  return new Promise((resolve) => {
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    const timer = setTimeout(() => {
      child.off("exit", onExit);
      resolve(false);
    }, timeoutMs);
    child.once("exit", onExit);
  });
}

/**
 * Health probes must work under two opposite firewall shapes:
 * - OpenSnitch often DROP’s curl while allowing the router Node process
 * - Cursor sandboxes / some hosts DROP Node outbound TCP while allowing curl
 * Bun’s in-process TCP/`fetch` against llama-server never leaves `opening`.
 * Prefer Node `http` first (no fork), then short curl fallback.
 */
function isBunRuntime(): boolean {
  return typeof (globalThis as { Bun?: unknown }).Bun !== "undefined";
}

function curlHttpOk(url: string, timeoutSec = 2): boolean {
  try {
    const out = execFileSync(
      "curl",
      ["-sS", "-m", String(timeoutSec), "-o", "/dev/null", "-w", "%{http_code}", url],
      {
        encoding: "utf8",
        timeout: (timeoutSec + 1) * 1000,
        // Idle ExactPath (no listener) is normal — never dump curl: (7) to stderr.
        stdio: ["ignore", "pipe", "ignore"],
      },
    ).trim();
    const code = Number(out);
    return code >= 200 && code < 300;
  } catch {
    return false;
  }
}

/** Fallback when OpenSnitch denies node/curl but still allows python3. */
function pythonHttpOk(url: string, timeoutSec = 2): boolean {
  try {
    const script =
      "import urllib.request,sys;\n" +
      "try:\n" +
      `  r=urllib.request.urlopen(${JSON.stringify(url)}, timeout=${timeoutSec});\n` +
      "  print(r.status)\n" +
      "except Exception:\n" +
      "  print(0)\n";
    const out = execFileSync("python3", ["-c", script], {
      encoding: "utf8",
      timeout: (timeoutSec + 1) * 1000,
      // Connection refused must stay quiet (idle unload is healthy).
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
    const code = Number(out);
    return code >= 200 && code < 300;
  } catch {
    return false;
  }
}

function httpProbe(
  url: string,
  timeoutMs: number,
): Promise<"ok" | "fail" | "timeout"> {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      res.resume();
      const code = res.statusCode ?? 0;
      resolve(code >= 200 && code < 300 ? "ok" : "fail");
    });
    req.on("error", () => resolve("fail"));
    req.on("timeout", () => {
      req.destroy();
      resolve("timeout");
    });
  });
}

function httpOk(url: string, timeoutMs: number): Promise<boolean> {
  return httpProbe(url, timeoutMs).then((r) => r === "ok");
}

function httpJsonGet<T>(url: string, timeoutMs = 3_000): Promise<T | null> {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      const chunks: Buffer[] = [];
      res.on("data", (c) => chunks.push(c as Buffer));
      res.on("end", () => {
        try {
          const raw = Buffer.concat(chunks).toString("utf8");
          resolve(JSON.parse(raw) as T);
        } catch {
          resolve(null);
        }
      });
    });
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      req.destroy();
      resolve(null);
    });
  });
}

/**
 * ExactPath health uses async UDS/TCP Node http only (engineHttp).
 * Sync curl/python probes wedged the router event loop and mis-diagnosed
 * firewall TCP drops as "ctx too big" → endless step-down.
 * Legacy exports kept for callers; always false under UDS default.
 */
let preferCurlHealth = false;
/** @deprecated UDS path — never force python transport for ExactPath. */
export let preferPythonEngineTransport = false;
let lastHealthFirewallBlock = false;

async function probeHealthy(): Promise<boolean> {
  lastHealthFirewallBlock = false;
  preferPythonEngineTransport = false;
  preferCurlHealth = false;
  if (await engineHttpOk("/health", 2_000)) return true;
  if (await engineHttpOk("/v1/models", 2_000)) return true;
  return false;
}

function curlJsonGet<T>(url: string, timeoutSec = 3): T | null {
  try {
    const out = execFileSync(
      "curl",
      ["-sS", "-m", String(timeoutSec), url],
      {
        encoding: "utf8",
        timeout: (timeoutSec + 1) * 1000,
        stdio: ["ignore", "pipe", "ignore"],
      },
    );
    return JSON.parse(out) as T;
  } catch {
    return null;
  }
}

/** Live llama-server `meta.n_ctx` from `/v1/models` (1 request; no extra probeHealthy). */
export async function probeLiveEngineContext(): Promise<number | null> {
  type ModelsBody = { data?: Array<{ meta?: { n_ctx?: number } }> };
  const r = await engineHttpRequest("/v1/models", { timeoutMs: 3_000 });
  if (!r.ok) return null;
  try {
    const body = JSON.parse(r.body.toString("utf8")) as ModelsBody;
    const nCtx = body?.data?.[0]?.meta?.n_ctx;
    return typeof nCtx === "number" && nCtx > 0 ? nCtx : null;
  } catch {
    return null;
  }
}

/** Single-shot health + live context probe (avoids 4-7 sequential HTTP calls). */
async function probeEngineReadyAndContext(): Promise<{
  healthy: boolean;
  liveCtx: number | null;
}> {
  type ModelsBody = { data?: Array<{ meta?: { n_ctx?: number } }> };
  const r = await engineHttpRequest("/v1/models", { timeoutMs: 3_000 });
  if (r.ok) {
    let liveCtx: number | null = null;
    try {
      const body = JSON.parse(r.body.toString("utf8")) as ModelsBody;
      const nCtx = body?.data?.[0]?.meta?.n_ctx;
      if (typeof nCtx === "number" && nCtx > 0) liveCtx = nCtx;
    } catch {
      /* ignore parse */
    }
    return { healthy: true, liveCtx };
  }
  const ok = await engineHttpOk("/health", 2_000);
  return { healthy: ok, liveCtx: null };
}

async function syncLiveEngineContext(): Promise<number | null> {
  const live = await probeLiveEngineContext();
  if (!live) return null;
  state.contextSize = live;
  const persisted = readPersisted();
  if (persisted && persisted.contextSize !== live) {
    writePersisted({ ...persisted, contextSize: live });
  }
  return live;
}

async function waitHealthy(timeoutMs = 120_000): Promise<boolean> {
  const start = Date.now();
  let listenAt: number | null = null;
  /* Default 25s after bind — docs + product contract. Old 90s amplified
   * mis-diagnosed TCP firewall hangs into multi-minute step-down storms. */
  const hungMs = Math.max(
    10_000,
    Number(process.env.YSR_HEALTH_HUNG_MS || 25_000),
  );
  const transport = engineUseUnixSocket()
    ? `uds:${engineSocketPath()}`
    : `tcp:127.0.0.1:${enginePort()}`;
  while (Date.now() - start < timeoutMs) {
    if (
      state.proc &&
      (state.proc.exitCode !== null || state.proc.signalCode !== null)
    ) {
      return false;
    }
    if (await probeHealthy()) return true;
    /* llama-server often binds before /health answers. If mute after bind,
     * treat as hung (true OOM/ctx stall) — not a firewall TCP drop. */
    if (listenAt == null && engineListenerPresent()) {
      listenAt = Date.now();
    }
    if (listenAt != null && Date.now() - listenAt >= hungMs) {
      try {
        fs.appendFileSync(
          path.join(ysrHome(), "logs", "engine.log"),
          `health hung: listening on ${transport} for ${hungMs}ms without HTTP 2xx — may step context down\n`,
        );
      } catch {
        /* ignore log errors */
      }
      return false;
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  return false;
}

function findListenerPid(port: number): number | null {
  if (engineUseUnixSocket()) {
    if (state.proc?.pid && pidAlive(state.proc.pid)) return state.proc.pid;
    const sock = engineSocketPath();
    if (!fs.existsSync(sock)) return null;
    try {
      const out = execSync("ss -xlpn 2>/dev/null || true", {
        encoding: "utf8",
      });
      for (const line of out.split("\n")) {
        if (!line.includes(sock)) continue;
        const m = /pid=(\d+)/.exec(line);
        if (m) return Number(m[1]);
      }
    } catch {
      /* ignore */
    }
    const persisted = readPersisted();
    if (persisted && pidAlive(persisted.pid)) return persisted.pid;
    return null;
  }
  try {
    const out = execSync(`ss -ltnp 'sport = :${port}' 2>/dev/null || true`, {
      encoding: "utf8",
    });
    const m = /pid=(\d+)/.exec(out);
    return m ? Number(m[1]) : null;
  } catch {
    return null;
  }
}

function applyAdoptedLaunchFlags(
  persisted: PersistedEngine,
  pidForArgv?: number | null,
): void {
  const flags = restoreLaunchFlagsFromPersist({
    ...persisted,
    pid: pidForArgv ?? persisted.pid,
  });
  state.flashAttn = flags.flashAttn;
  state.speculative = flags.speculative;
  state.draftModel = flags.draftModel;
  state.mmprojPath = flags.mmprojPath;
  if (flags.nLayers != null) state.nLayers = flags.nLayers;
}

/** Adopt an Engine process started by a previous router instance if still healthy. */
export async function adoptEngineIfRunning(): Promise<EngineStatus> {
  ensureYsrDirs();
  const persisted = readPersisted();
  if (persisted && pidAlive(persisted.pid) && (await probeHealthy())) {
    state.proc = null;
    state.modelId = persisted.modelId;
    state.modelPath = persisted.modelPath;
    state.binary = persisted.binary;
    state.contextSize = persisted.contextSize ?? null;
    state.nGpuLayers = persisted.nGpuLayers ?? null;
    state.fitless = Boolean(persisted.fitless);
    applyAdoptedLaunchFlags(persisted);
    /* Backfill status fields for older engine.json written before this schema. */
    if (
      typeof persisted.flashAttn !== "boolean" ||
      typeof persisted.speculative !== "boolean" ||
      persisted.mmprojPath === undefined
    ) {
      writePersisted({
        ...persisted,
        flashAttn: state.flashAttn,
        speculative: state.speculative,
        draftModel: state.draftModel,
        mmprojPath: state.mmprojPath,
        nLayers: state.nLayers ?? persisted.nLayers,
      });
    }
    await syncLiveEngineContext();
    // Adopted engines already answered /health — treat as warm so status does
    // not look "not ready" after serve restarts (warmup only runs on spawn).
    state.warmed = true;
    return getEngineStatus();
  }
  if (await probeHealthy()) {
    const pid = findListenerPid(enginePort());
    const argv = pid ? readProcArgv(pid) : null;
    const inferred = argv ? inferLaunchFlagsFromArgv(argv) : null;
    const inferredModelPath = inferred?.modelPath || null;
    const matchedCatalog = inferredModelPath
      ? resolveCatalogModel(inferredModelPath)
      : null;
    const modelPath =
      persisted?.modelPath ||
      inferredModelPath ||
      (persisted?.modelId ? findCatalogModel(persisted.modelId)?.path : null) ||
      null;
    const modelId =
      persisted?.modelId ||
      matchedCatalog?.id ||
      (modelPath ? path.basename(modelPath, ".gguf") : "unknown");
    const binary =
      persisted?.binary || resolveLlamaServerBinaryDefault() || "unknown";
    state.proc = null;
    state.modelId = modelId;
    state.modelPath = modelPath;
    state.binary = binary === "unknown" ? null : binary;
    if (persisted) {
      applyAdoptedLaunchFlags({ ...persisted, pid: pid ?? persisted.pid }, pid);
    } else if (inferred) {
      state.flashAttn = inferred.flashAttn;
      state.speculative = inferred.speculative;
      state.draftModel = inferred.draftModel;
      state.mmprojPath = inferred.mmprojPath;
    }
    if (pid) {
      writePersisted({
        pid,
        modelId,
        modelPath: modelPath || "",
        binary,
        port: enginePort(),
        contextSize: persisted?.contextSize,
        nGpuLayers: persisted?.nGpuLayers,
        nLayers: state.nLayers ?? persisted?.nLayers,
        fitless: persisted?.fitless,
        flashAttn: state.flashAttn,
        speculative: state.speculative,
        draftModel: state.draftModel,
        mmprojPath: state.mmprojPath,
        lastActivityAt: persisted?.lastActivityAt,
      });
    }
    await syncLiveEngineContext();
    state.warmed = true;
    return getEngineStatus();
  }
  if (persisted && !pidAlive(persisted.pid)) writePersisted(null);
  return getEngineStatus();
}

export function getEngineStatus(): EngineStatus {
  const persisted = readPersisted();
  const pid: number | null =
    state.proc && state.proc.exitCode === null && state.proc.pid
      ? state.proc.pid
      : persisted && pidAlive(persisted.pid)
        ? persisted.pid
        : null;
  const binary = state.binary || persisted?.binary || null;
  const binInfo = binary
    ? {
        path: binary,
        accel: probeLlamaBinaryAccel(binary),
        yeHook: /ye-llama/i.test(binary) || path.basename(binary).startsWith("ye-"),
        score: 0,
      }
    : null;
  const hw = probeHardware();
  const running = Boolean(pid);
  return {
    running,
    phase: running ? "running" : "idle",
    port: enginePort(),
    baseUrl: engineBaseUrl(),
    modelId: state.modelId || persisted?.modelId || null,
    modelPath: state.modelPath || persisted?.modelPath || null,
    pid,
    binary,
    binaryAccel: binInfo?.accel || null,
    fitless: state.fitless || persisted?.fitless,
    contextSize: state.contextSize ?? persisted?.contextSize,
    nGpuLayers: state.nGpuLayers ?? persisted?.nGpuLayers,
    nLayers: state.nLayers ?? undefined,
    flashAttn: state.flashAttn,
    speculative: state.speculative,
    draftModel: state.draftModel,
    mmprojPath: state.mmprojPath || persisted?.mmprojPath || null,
    warmed: state.warmed,
    hardware: {
      backend: hw.backend,
      gpuName: hw.gpuName,
      vramBytes: hw.vramBytes,
      ramBytes: hw.ramBytes,
      vramSource: hw.vramSource,
    },
  };
}

/** Lean status for /health — no nvidia-smi, no binary accel probe. */
export function getEngineHealthSnapshot(): {
  running: boolean;
  phase: "running" | "idle";
  port: number;
  baseUrl: string;
  modelId: string | null;
  modelPath: string | null;
  pid: number | null;
  contextSize: number | null;
  mmprojPath: string | null;
} {
  const persisted = readPersisted();
  const ownedOrPersistedPid: number | null =
    state.proc && state.proc.exitCode === null && state.proc.pid
      ? state.proc.pid
      : persisted && pidAlive(persisted.pid)
        ? persisted.pid
        : null;
  const pid = ownedOrPersistedPid ?? findListenerPid(enginePort());
  const running = pid != null;
  return {
    running,
    phase: running ? "running" : "idle",
    port: enginePort(),
    baseUrl: engineBaseUrl(),
    modelId: state.modelId || persisted?.modelId || null,
    modelPath: state.modelPath || persisted?.modelPath || null,
    pid,
    contextSize: state.contextSize ?? persisted?.contextSize ?? null,
    mmprojPath: state.mmprojPath || persisted?.mmprojPath || null,
  };
}

/** Router OpenAI port (serve), distinct from ExactPath enginePort. */
export function routerPort(): number {
  return Number(process.env.YSR_PORT || 18765);
}

/** Quiet probe — used by `engine status` human summary. */
export async function probeRouterListening(): Promise<boolean> {
  const url = `http://127.0.0.1:${routerPort()}/health`;
  if (await httpOk(url, 800)) return true;
  if (curlHttpOk(url, 1)) return true;
  return pythonHttpOk(url, 1);
}

/**
 * Human lines for `engine status` — idle ExactPath is healthy when the router
 * is up; connection-refused probes must never dump stack traces.
 */
export function formatEngineStatusSummary(
  st: EngineStatus,
  opts?: { routerUp?: boolean | null; idleUnloadSec?: number },
): string[] {
  const lines: string[] = [];
  const ttl =
    opts?.idleUnloadSec ??
    Number(process.env.YSR_IDLE_UNLOAD_SEC || 600);
  if (st.running) {
    lines.push(
      `ExactPath: running (${st.modelId || "unknown"}` +
        (st.mmprojPath ? ", vision/--mmproj" : "") +
        `, pid ${st.pid ?? "?"})`,
    );
  } else {
    lines.push(
      `ExactPath: idle (no llama-server on :${st.port}) — normal after ` +
        `~${Math.max(1, Math.round(ttl / 60))}m idle unload; chat/load warms it again.`,
    );
  }
  if (opts?.routerUp === true) {
    lines.push(`Router (:${routerPort()}): up`);
  } else if (opts?.routerUp === false) {
    lines.push(
      `Router (:${routerPort()}): down — start Yodia Smart Router (AI → Providers) or \`serve\`.`,
    );
  }
  if (st.hardware?.gpuName) {
    lines.push(
      `GPU: ${st.hardware.gpuName} (${st.hardware.backend || "unknown"})`,
    );
  }
  return lines;
}

export async function stopEngine(): Promise<void> {
  const persisted = readPersisted();
  const child = state.proc;
  if (child && child.exitCode === null) {
    try {
      child.kill("SIGTERM");
    } catch {
      /* ignore */
    }
    if (!(await waitChildExit(child, 2_000))) {
      try {
        child.kill("SIGKILL");
      } catch {
        /* ignore */
      }
      await waitChildExit(child, 1_000);
    }
  } else if (persisted && pidAlive(persisted.pid)) {
    const orphanPid = persisted.pid;
    try {
      process.kill(orphanPid, "SIGTERM");
    } catch {
      /* ignore */
    }
    const deadline = Date.now() + 2_000;
    while (pidAlive(orphanPid) && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 100));
    }
    if (pidAlive(orphanPid)) {
      try {
        process.kill(orphanPid, "SIGKILL");
      } catch {
        /* ignore */
      }
      const killDeadline = Date.now() + 1_000;
      while (pidAlive(orphanPid) && Date.now() < killDeadline) {
        await new Promise((r) => setTimeout(r, 50));
      }
    }
  }
  clearResidentState();
  writePersisted(null);
  unlinkEngineSocket();
}

/**
 * Clamp requested context floor against the model's GGUF max and env/step-down caps.
 * Prevents reload thrash on models whose native context_length < HARNESS_CTX_FLOOR.
 *
 * `YSR_CTX_CAP` below the harness floor is ignored when the GGUF can do ≥65k —
 * leftover bench caps (e.g. 8192) must not pin ExactPath undersized for EVO.
 * Health step-down still uses `ctxCap` (explicit ladder), not the env.
 */
export function computeEffectiveRequiredContext(opts: {
  requestedCtx?: number | null;
  modelMaxCtx?: number | null;
  envCap?: number | null;
  ctxCap?: number | null;
}): number {
  const rawRequired =
    opts.requestedCtx && opts.requestedCtx > 0
      ? Math.floor(opts.requestedCtx)
      : HARNESS_CTX_FLOOR;
  const modelMax =
    opts.modelMaxCtx && opts.modelMaxCtx > 0
      ? Math.max(2_048, Math.floor(opts.modelMaxCtx))
      : Number.POSITIVE_INFINITY;
  let cap = modelMax;
  if (opts.envCap && opts.envCap > 0) {
    const env = Math.floor(opts.envCap);
    const ignoreStaleBenchCap =
      env < HARNESS_CTX_FLOOR && modelMax >= HARNESS_CTX_FLOOR;
    if (!ignoreStaleBenchCap) {
      cap = Math.min(cap, env);
    }
  }
  if (opts.ctxCap && opts.ctxCap > 0) {
    cap = Math.min(cap, Math.floor(opts.ctxCap));
  }
  return Math.max(1, Math.min(rawRequired, cap));
}

/**
 * After a successful ExactPath load from peer weights, copy into YSR's owned
 * models dir when disk allows. Aligns resident identity to the owned path so
 * the next ensure does not thrash-reload; mmap still holds the peer FD until unload.
 */
function adoptOwnedAfterSuccessfulLoad(
  model: CatalogModel | null,
): CatalogModel | null {
  if (!model) return null;
  try {
    const adopted = adoptPeerModelIntoOwnedCache(model);
    if (
      adopted.path !== model.path &&
      state.modelPath &&
      (path.resolve(state.modelPath) === path.resolve(model.path) ||
        (adopted.peer_source_path &&
          path.resolve(state.modelPath) ===
            path.resolve(adopted.peer_source_path)))
    ) {
      state.modelPath = adopted.path;
      const persisted = readPersisted();
      if (persisted) {
        writePersisted({ ...persisted, modelPath: adopted.path });
      }
    }
    return adopted;
  } catch (err) {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `own-cache: adopt error: ${err instanceof Error ? err.message : String(err)}\n`,
    );
    return model;
  }
}

/**
 * Ensure ExactPath llama-server is serving the given catalog model.
 * Independent of LM Studio / Ollama apps.
 */
export async function ensureEngineModel(
  modelIdOrPath: string,
  opts?: {
    contextSize?: number;
    /** Hard cap for this attempt (step-down retries). */
    ctxCap?: number;
    qualityMode?: "verified" | "calibrated" | "turbo_research";
    /** @internal contexts already tried during health step-down */
    _triedCtx?: number[];
    /** @internal full descending ladder from the first plan */
    _ladder?: number[];
    /** @internal wall-clock start of the outermost ensure (ms) */
    _ensureStartedAt?: number;
    /** @internal count of health-failure step-downs so far */
    _stepDownCount?: number;
    /** @internal already tried YSR engine CDN heal once */
    _engineReleaseRetried?: boolean;
  },
): Promise<EngineStatus> {
  ensureYsrDirs();
  const ownedProcLive = Boolean(
    state.proc && state.proc.exitCode === null && state.proc.pid && pidAlive(state.proc.pid),
  );
  if (!ownedProcLive) {
    await adoptEngineIfRunning();
  }

  let model: CatalogModel | null = resolveCatalogModel(modelIdOrPath);
  let modelPath = model?.path;
  if (!modelPath && fs.existsSync(modelIdOrPath)) {
    modelPath = path.resolve(modelIdOrPath);
  }
  if (!modelPath || !fs.existsSync(modelPath)) {
    const bare = normalizeCatalogId(modelIdOrPath);
    const stale = findCatalogModel(modelIdOrPath);
    const hint = stale?.path
      ? ` Catalog still points at missing file: ${stale.path} (re-import or pick a peer copy).`
      : " Run: yodia-smart-router models import <gguf> or models import-lms.";
    return {
      ...getEngineStatus(),
      running: false,
      error: `Model weights not found for ${bare || modelIdOrPath}.${hint}`,
    };
  }

  /* Pick binary for this GGUF (Flint arch / Jinja \\xHH / Prism PQ2) before
   * preflight — same class of fix as LMS 0.4.28 (#30928/#30929). */
  let chatTemplateHint: string | undefined;
  let archHint: string | undefined;
  try {
    const earlyMeta = readGgufMeta(modelPath);
    chatTemplateHint = earlyMeta.chatTemplate;
    archHint = earlyMeta.architecture;
  } catch {
    /* path/name heuristics still apply */
  }
  const compat = inspectGgufPathRuntimeCompat(modelPath);
  const runtimeNeeds = runtimeNeedsForGguf({
    architecture: archHint,
    chatTemplate: chatTemplateHint,
    path: modelPath,
  });
  if (!compat.ok) {
    runtimeNeeds.prismPrivatePacking = true;
  }
  let binary = resolveLlamaServerBinaryForNeeds(runtimeNeeds);
  if (
    binary &&
    !opts?._engineReleaseRetried &&
    engineAutoUpdateEnabled() &&
    binaryTooOldForArch(binary, archHint)
  ) {
    try {
      const healed = await ensureEngineFromRelease({ force: true });
      process.env.YSR_LLAMA_SERVER = healed.path;
      binary = healed.path;
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `engine-release: upgraded binary for arch=${archHint || "?"} → ${healed.path} (${healed.assetUrl})\n`,
      );
    } catch (e) {
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `engine-release: preflight upgrade failed: ${e instanceof Error ? e.message : String(e)}\n`,
      );
    }
  }
  if (!binary) {
    return {
      ...getEngineStatus(),
      running: false,
      error:
        "No llama-server binary found. Set YSR_LLAMA_SERVER, run `ysr engine update`, or keep an LM Studio backend on disk.",
    };
  }
  /* Flint arch requires llama_model_flint (LMS 0.4.28+ / matching llama.cpp).
   * Soft peer fallback may still return a weak binary — fail closed here. */
  if (runtimeNeeds.flintArch && process.env.YSR_FLINT_ALLOW_WEAK !== "1") {
    const flintCaps = probeEngineBinaryCaps(binary);
    if (!flintCaps.flintArch) {
      const err =
        "This GGUF needs a llama-server with Flint support (llama_model_flint). " +
        "Use LM Studio 0.4.28+ backend, a recent llama.cpp build with Flint, " +
        "or set YSR_LLAMA_SERVER to that binary. Override with YSR_FLINT_ALLOW_WEAK=1 (unsupported).";
      try {
        fs.appendFileSync(
          path.join(ysrHome(), "logs", "engine.log"),
          `preflight: refuse Flint load — weak binary ${binary}\n`,
        );
      } catch {
        /* ignore */
      }
      return {
        ...getEngineStatus(),
        running: false,
        error: err,
      };
    }
  }
  try {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `binary: ${binary} needs=${JSON.stringify(runtimeNeeds)}\n`,
    );
  } catch {
    /* ignore */
  }

  /* Prism PQ2_0/PTQ1_0 (ggml 142/143) — stock ExactPath cannot load; never
   * burn minutes of ctx step-down pretending it is a context/VRAM problem.
   * Skip the refuse when the resolved binary is a PrismML fork (or
   * YSR_ALLOW_PRISM_PACKING=1 / YSR_LLAMA_SERVER points at one). */
  if (!compat.ok) {
    if (!llamaBinarySupportsPrismPrivatePacking(binary)) {
      const err =
        compat.message ||
        `GGUF packing unsupported by ExactPath llama-server (${compat.packing || "unknown"}).`;
      try {
        fs.appendFileSync(
          path.join(ysrHome(), "logs", "engine.log"),
          `preflight: refuse load — ${err}\n`,
        );
      } catch {
        /* ignore */
      }
      return {
        ...getEngineStatus(),
        running: false,
        error: err,
      };
    }
    try {
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `preflight: allow Prism-private ${compat.packing || "pack"} via ${binary}\n`,
      );
    } catch {
      /* ignore */
    }
  }

  const modelId = model?.id || path.basename(modelPath, ".gguf");
  const st = getEngineStatus();
  const sameResidentPath =
    st.running &&
    Boolean(st.modelPath) &&
    path.resolve(st.modelPath!) === path.resolve(modelPath);
  const probe = sameResidentPath
    ? await probeEngineReadyAndContext()
    : { healthy: false, liveCtx: null as number | null };
  if (sameResidentPath && probe.healthy) {
    const liveCtx = probe.liveCtx;
    let modelMaxCtx = model?.context_length;
    if (!modelMaxCtx || modelMaxCtx <= 0) {
      try {
        modelMaxCtx = readGgufMeta(modelPath).contextLength;
      } catch {
        modelMaxCtx = undefined;
      }
    }
    const envCap = Number(process.env.YSR_CTX_CAP || 0);
    // Job/harness floor clamped to model's achievable max — never tear down
    // an already-maxed <65k model or a ≥65k resident on every turn.
    const requiredCtx = computeEffectiveRequiredContext({
      requestedCtx: opts?.contextSize,
      modelMaxCtx,
      envCap: Number.isFinite(envCap) && envCap > 0 ? envCap : undefined,
      ctxCap: opts?.ctxCap,
    });
    const plannedMmproj = resolveEngineMmprojPath(model, modelPath);
    const runningMmproj = (st.mmprojPath || "").trim();
    const needVisionReload =
      Boolean(plannedMmproj) &&
      (!runningMmproj ||
        path.resolve(runningMmproj) !== path.resolve(plannedMmproj));
    const needFloorReload =
      liveCtx != null &&
      shouldReloadEngineForContext(liveCtx, requiredCtx);
    if (needFloorReload) {
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `reload: live n_ctx=${liveCtx} < required=${requiredCtx} (undersized)\n`,
      );
    } else if (needVisionReload) {
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `reload: vision mmproj missing (planned=${plannedMmproj})\n`,
      );
    } else {
      /* live meets job/harness floor (incl. llama-server align), probe failed,
       * or live is larger than a free-VRAM-shrunken plan — keep resident. */
      if (liveCtx != null) {
        state.contextSize = liveCtx;
        const persisted = readPersisted();
        if (persisted && persisted.contextSize !== liveCtx) {
          writePersisted({ ...persisted, contextSize: liveCtx });
        }
      }
      adoptOwnedAfterSuccessfulLoad(model);
      return getEngineStatus();
    }
  } else if (st.running && sameResidentPath && !probe.healthy) {
    /* Pid present (or zombie) but HTTP dead — reap before reload so the next
     * request does not sit on health timeouts with VRAM still reserved. */
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `reload: pid=${st.pid ?? "?"} unhealthy — forcing restart\n`,
    );
  }

  await stopEngine();

  /* Always re-read GGUF + host — every load is a fresh plan for this model.
   * Fresh + reclaim wait: cached/stale free VRAM from the just-killed GPU
   * resident used to plan `-ngl 0` (all-RAM ≈ 1 tok/s) while the 3090 sat idle. */
  if (model) {
    model = refreshCatalogModelMeta(model);
  }
  const hw = await probeHardwareForExactPathLoad();
  const cpuOnly = hw.cpuOnly;
  const weightBytes = fs.statSync(modelPath).size;
  let meta: ReturnType<typeof readGgufMeta>;
  try {
    meta = readGgufMeta(modelPath);
  } catch (err) {
    return {
      ...getEngineStatus(),
      running: false,
      error: `Cannot read GGUF metadata: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  /* Vision: attach sibling/catalog mmproj by default (ExactPath reserves VRAM).
   * YSR_VISION=0 forces text-only. */
  const mmproj = resolveEngineMmprojPath(model, modelPath);
  const mmprojBytes =
    mmproj && fs.existsSync(mmproj) ? fs.statSync(mmproj).size : 0;

  const draftGgufEnv = (process.env.YSR_DRAFT_GGUF || "").trim();
  const draftPick = resolveDraftModel(model);
  const draftPathCand =
    (draftGgufEnv && fs.existsSync(draftGgufEnv) && draftGgufEnv) ||
    draftPick.path ||
    "";
  const draftBytes =
    draftPathCand && fs.existsSync(draftPathCand)
      ? fs.statSync(draftPathCand).size
      : 0;

  const jobFloor =
    opts?.contextSize && opts.contextSize > 0
      ? opts.contextSize
      : Number(process.env.YSR_JOB_FLOOR_CTX || HARNESS_CTX_FLOOR);

  const forceSpec = process.env.YSR_SPECULATIVE === "1";
  const allowSpec = process.env.YSR_SPECULATIVE !== "0";

  /* EstimatePath dim profile + YE profile gate (feeds ngram policy). */
  let yeGate = resolveYeGate(null, opts?.qualityMode || "verified");
  try {
    const existing = readEngineProfile(modelId);
    const prof =
      existing && process.env.YSR_REPROFILE !== "1"
        ? existing
        : profileModelEstimatePath(
            modelId,
            modelPath,
            opts?.qualityMode || "verified",
          );
    yeGate = resolveYeGate(prof, opts?.qualityMode || "verified");
  } catch (err) {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `profile error: ${err instanceof Error ? err.message : String(err)}\n`,
    );
  }

  const caps = probeEngineBinaryCaps(binary);
  // context_size from Yodia is the job/harness *floor*. ExactPath power-grows
  // into the soft mid-ladder window (131k–174k by default; YSR_CTX_SOFT_TARGET)
  // with max GPU layers + RAM spill — not razor 262k and not a 65k lock.
  // lockContext stays off so chat warm uses the same smart path as LMS/Ornith.
  let exact = planExactPath({
    meta,
    weightBytes,
    hw,
    jobFloorCtx: jobFloor,
    lockContext: false,
    ctxCap: opts?.ctxCap,
    qualityMode: opts?.qualityMode || "verified",
    mmprojBytes,
    draftPath: draftPathCand || null,
    draftBytes,
    allowSpec,
    forceSpec,
    autoNgram: yeGate.autoNgram,
    binaryCaps: caps,
  });

  /* Last resort: if placement still chose all-CPU but the GGUF + soft KV fit
   * in card total VRAM, replan with a total-VRAM credit (never ship ngl=0 on a
   * 24 GiB CUDA host for a ~16 GiB Qwen just because free was poisoned). */
  if (
    !cpuOnly &&
    exact.nGpuLayers <= 0 &&
    hw.vramBytes > 0 &&
    process.env.YSR_ALLOW_CPU_WEIGHT_DUMP !== "1"
  ) {
    const softKv =
      Math.min(exact.contextSize || jobFloor, 174_763) * (exact.plan.bytesPerToken || 36 * 1024);
    const need =
      weightBytes + mmprojBytes + softKv + 1024 * 1024 * 1024;
    if (need < hw.vramBytes * 0.95) {
      const credited = {
        ...hw,
        vramFreeBytes: Math.max(
          hw.vramFreeBytes ?? 0,
          Math.floor(hw.vramBytes * 0.92),
        ),
      };
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `vram-credit: refuse ngl=0 (free=${((hw.vramFreeBytes ?? 0) / 1024 ** 3).toFixed(1)}GiB) — replan with total credit\n`,
      );
      exact = planExactPath({
        meta,
        weightBytes,
        hw: credited,
        jobFloorCtx: jobFloor,
        lockContext: false,
        ctxCap: opts?.ctxCap,
        qualityMode: opts?.qualityMode || "verified",
        mmprojBytes,
        draftPath: draftPathCand || null,
        draftBytes,
        allowSpec,
        forceSpec,
        autoNgram: yeGate.autoNgram,
        binaryCaps: caps,
      });
    }
  }

  let ngl = exact.nGpuLayers;
  const nLayers = exact.nLayers;
  const plan = exact.plan;
  const placement = exact.placement;
  const moePlacement = exact.moe;
  const census = exact.census;
  const yeCpuLayers = Number(process.env.YSR_YE_CPU_LAYERS || "0");
  const isYeBin = path.basename(binary).startsWith("ye-");
  if (!cpuOnly && isYeBin && yeCpuLayers > 0 && nLayers > yeCpuLayers) {
    ngl = Math.max(0, nLayers - yeCpuLayers);
  }
  if (process.env.YSR_YE_CPU_ONLY === "1" || plan.computeMode === "cpu") {
    ngl = 0;
  }

  const port = enginePort();
  const listenHost = engineListenHost();
  const slotsDir = path.join(ysrHome(), "slots");
  fs.mkdirSync(slotsDir, { recursive: true });
  unlinkEngineSocket();

  /* Exclusive Engine = 1 slot (Yodia chat), not llama-server's auto n_parallel=4.
   * Default --host is a UNIX socket path (…/engine.sock) so deny-by-default
   * TCP firewalls cannot wedge Node↔ExactPath. YSR_ENGINE_TCP=1 → 127.0.0.1. */
  const args = [
    "-m",
    modelPath,
    "--host",
    listenHost,
    "--port",
    String(port),
    "-c",
    String(exact.contextSize),
    "-ngl",
    String(ngl),
    "-np",
    "1",
    "--jinja",
    // Expose GET/POST /slots for cancel + Yodia session KV save/restore.
    "--slots",
    "--slot-save-path",
    slotsDir,
  ];
  /* Flint / modern Jinja: if the GGUF template uses \xHH and this binary's
   * lexer cannot parse it (pre-#30929), pass a sanitized template file —
   * same class of fix as LM Studio 0.4.28. */
  const needs = runtimeNeedsForGguf({
    architecture: meta.architecture,
    chatTemplate: meta.chatTemplate,
    path: modelPath,
  });
  const glm47Style = ggufLooksGlm47StyleTools({
    architecture: meta.architecture,
    chatTemplate: meta.chatTemplate,
    path: modelPath,
  });
  if (needs.flintArch && !caps.flintArch) {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `warn: GGUF arch looks like Flint but binary may lack llama_model_flint (${binary})\n`,
    );
  }
  const patchedTpl = maybeWriteSanitizedChatTemplate({
    template: meta.chatTemplate || "",
    binarySupportsJinjaHex: caps.jinjaHexEscapes,
  });
  if (patchedTpl?.path && caps.chatTemplateFile) {
    args.push("--chat-template-file", patchedTpl.path);
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `chat-template: sanitized hex escapes → ${patchedTpl.path}\n`,
    );
  } else if (patchedTpl && !caps.chatTemplateFile) {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `warn: template needs \\xHH sanitize but binary lacks --chat-template-file\n`,
    );
  }
  /* Reasoning extract → message.reasoning_content. For glm47/Flint family this
   * is ExactPath's equivalent of vLLM --reasoning-parser glm47 (llama-server
   * only offers deepseek/deepseek-legacy/none). Non-glm47 reasoning GGUFs
   * (Qwen/Bonsai) keep the same deepseek extract. */
  const reasoningTpl = ggufLooksReasoning(meta);
  if (reasoningTpl) {
    args.push("--reasoning-format", "deepseek");
  }
  if (glm47Style) {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      reasoningTpl
        ? "chat-path: glm47-style tools (+ deepseek reasoning extract)\n"
        : "chat-path: glm47-style tools\n",
    );
  }
  if (mmproj && fs.existsSync(mmproj)) {
    args.push("--mmproj", mmproj);
  }
  if (
    process.env.YSR_FLASH_ATTN === "1" ||
    process.env.YSR_FLASH_ATTN === "on" ||
    (plan.flashAttn && process.env.YSR_FLASH_ATTN !== "0")
  ) {
    args.push("-fa", "on");
  }
  if (process.env.YSR_NO_MMAP === "1") {
    if (caps.loadMode || llamaBinarySupportsPrismPrivatePacking(binary)) {
      args.push("--load-mode", "none");
    } else {
      args.push("--no-mmap");
    }
  }
  args.push(
    ...exact.moeArgs,
    ...exact.placementArgs,
    ...exact.moeCacheArgs,
  );

  const launch = exact.launch;
  appendEngineSpeedArgs(args, launch, { gpuResident: exact.gpuResident });

  /* CPU ExactPath: optional mlock when RAM allows (skip if fitless). */
  if (
    (plan.computeMode === "cpu" || cpuOnly) &&
    process.env.YSR_MLOCK !== "0" &&
    !plan.fitless &&
    hw.ramBytes > weightBytes * 2
  ) {
    args.push("--mlock");
  }

  const draftPath = draftPathCand;
  const spec = exact.speculative;
  let speculativeOn = false;
  if (spec.specType) {
    args.push("--spec-type", spec.specType);
    speculativeOn = true;
  }
  // In-model MTP (Qwen) needs draft-n-max without `-md`. Sibling MTP heads
  // (Gemma) use `-md` below — same as Pythagoras `spec-draft-n-max = 2`.
  if (
    spec.specType &&
    /mtp/i.test(spec.specType) &&
    spec.draftNMax > 0 &&
    !(
      spec.useDraft &&
      draftPath &&
      fs.existsSync(draftPath) &&
      draftPath !== modelPath
    )
  ) {
    args.push("--spec-draft-n-max", String(Math.min(spec.draftNMax, 6)));
  }
  if (
    spec.useDraft &&
    draftPath &&
    fs.existsSync(draftPath) &&
    draftPath !== modelPath
  ) {
    args.push("-md", draftPath);
    args.push("--spec-draft-ngl", String(99));
    if (spec.draftNMax > 0) {
      args.push("--spec-draft-n-max", String(spec.draftNMax));
    }
    speculativeOn = true;
  } else if (spec.specType && /ngram/i.test(spec.specType) && spec.draftNMax > 0) {
    args.push("--spec-draft-n-max", String(Math.min(spec.draftNMax, 8)));
  }

  let prefetchReport = undefined as ReturnType<typeof prefetchModelFile> | undefined;
  const doPrefetch = process.env.YSR_PREFETCH !== "0";
  if (doPrefetch) {
    if (plan.fitless) {
      recordFitlessLoad(cpuOnly ? "ram_disk" : "gpu_ram_disk");
    }
    const prefMax = Number(
      process.env.YSR_PREFETCH_BYTES ||
        (plan.fitless ? 256 * 1024 * 1024 : 64 * 1024 * 1024),
    );
    const orbit = placement
      ? orbitRanges(census.tensors, placement.assignment, {
          maxBytes: prefMax,
        })
      : [];
    prefetchReport = orbit.length
      ? prefetchRanges(modelPath, orbit)
      : prefetchModelFile(modelPath, { maxBytes: prefMax });
    if (speculativeOn && draftPath && spec.useDraft) {
      prefetchModelFile(draftPath, {
        maxBytes: Math.min(prefMax, 64 * 1024 * 1024),
      });
    }
    const layersGpu = cpuOnly || plan.computeMode === "cpu" ? 0 : Math.min(ngl, nLayers);
    const tiers = planHierarchyTiers({
      weightBytes,
      vramBytes: hw.vramBytes,
      ramBytes: hw.ramBytes,
      diskBytes: hw.diskBytes || 500 * 1024 ** 3,
      nLayers,
      vramReserveBytes: plan.contextSize * plan.bytesPerToken,
    });
    writeHierarchyTelemetry(ysrHome(), {
      at: new Date().toISOString(),
      weight_bytes: weightBytes,
      fitless: plan.fitless || tiers.fitless,
      layers_gpu: layersGpu,
      layers_ram: Math.max(0, nLayers - layersGpu),
      layers_disk: tiers.layersDisk,
      compute_mode: plan.computeMode,
      hybrid: Boolean(plan.hybrid) || (layersGpu > 0 && layersGpu < nLayers),
      pack_source: plan.packSource,
      hierarchy_tiers: tiers,
      prefetch: prefetchReport,
      exact_fingerprint: exact.fingerprint,
      moe: moePlacement
        ? {
            n_cpu_moe: moePlacement.nCpuMoe,
            experts_spilled: exact.expertsSpilled,
            moe_cache_mib: exact.moeCacheMiB,
            reason: moePlacement.reason,
          }
        : null,
    });
  }

  const logPath = path.join(ysrHome(), "logs", "engine.log");
  const logFd = fs.openSync(logPath, "a");
  const accelHint = probeLlamaBinaryAccel(binary);
  fs.writeSync(
    logFd,
    `\n--- engine start ${new Date().toISOString()} model=${modelId} backend=${hw.backend} accel=${accelHint} gpu=${hw.gpuName || "none"} vram=${(hw.vramBytes / 1024 ** 3).toFixed(1)}GiB free=${((hw.vramFreeBytes ?? hw.vramBytes) / 1024 ** 3).toFixed(1)}GiB mode=${plan.computeMode} hybrid=${plan.hybrid} pack=${plan.packSource} fitless=${plan.fitless} flashAttn=${
      process.env.YSR_FLASH_ATTN === "1" ||
      process.env.YSR_FLASH_ATTN === "on" ||
      (plan.flashAttn && process.env.YSR_FLASH_ATTN !== "0")
    } speculative=${speculativeOn} spec=${spec.specType || "none"} draft=${spec.useDraft ? draftPath || "none" : "none"} prefer_ngram=${spec.preferNgram} ctx=${exact.contextSize}/${exact.modelMaxCtx} bpt=${(plan.bytesPerToken / 1024).toFixed(1)}KiB ngl=${ngl}/${nLayers} moe=${moePlacement ? `cpu${moePlacement.nCpuMoe}/${nLayers}` : "none"} moe_cache=${exact.moeCacheMiB || 0}MiB experts_spill=${exact.expertsSpilled} placement=${placement ? describePlacement(placement) : "none"} batch=${launch.batchSize}/${launch.ubatchSize} ctk=${launch.cacheTypeK} ye=${isYeBin} ye_gate=${yeGate.acceptRate.toFixed(2)}/${yeGate.preferredKind} fp=${exact.fingerprint} ---\n`,
  );
  /* Default verified for correctness; calibrated/turbo are opt-in speed modes.
   * Profile gate can suggest YE when accept_rate is strong (still off in verified). */
  const qMode = opts?.qualityMode || process.env.YSR_QUALITY_MODE || "verified";
  const yeOn =
    process.env.GGML_YE_ESTIMATE === "1" ||
    process.env.YSR_YE_ENABLE === "1" ||
    (yeGate.suggestYe && process.env.YSR_YE_ENABLE !== "0");
  const accel = accelHint;
  const proc = spawn(binary, args, {
    stdio: ["ignore", logFd, logFd],
    detached: false,
    cwd: path.dirname(binary),
    /* llamaBinaryLibEnv puts the binary's own libs first and strips foreign
     * LMS/llama.cpp backend dirs so ambient CUDA probes cannot break Vulkan. */
    env: withCudaLibraryPath(binary, accel, {
      ...llamaBinaryLibEnv(binary),
      ...yeGate.env,
      GGML_YE_ESTIMATE: yeOn ? "1" : "0",
      YSR_QUALITY_MODE: qMode,
      GGML_YE_MODE: qMode === "turbo_research" ? "turbo" : qMode,
      YSR_HOME: ysrHome(),
    }),
  });
  state.proc = proc;
  state.modelId = modelId;
  state.modelPath = modelPath;
  state.binary = binary;
  state.contextSize = exact.contextSize;
  state.nGpuLayers = ngl;
  state.nLayers = nLayers;
  state.flashAttn =
    process.env.YSR_FLASH_ATTN === "1" ||
    process.env.YSR_FLASH_ATTN === "on" ||
    (plan.flashAttn && process.env.YSR_FLASH_ATTN !== "0");
  state.fitless = plan.fitless;
  state.warmed = false;
  state.speculative = speculativeOn;
  state.draftModel = spec.useDraft ? draftPath || null : null;
  state.mmprojPath = mmproj && fs.existsSync(mmproj) ? path.resolve(mmproj) : null;

  proc.on("exit", () => {
    if (state.proc === proc) {
      // Idle unload / crash: clear identity so /health and `engine status`
      // do not look like a half-loaded resident (running:false + stale modelId).
      clearResidentState();
      writePersisted(null);
    }
  });
  /* Keep the child referenced under `serve` so SIGCHLD is reaped (unref left
   * zombies after idle unload). CLI `engine start` still exits: it adopts via
   * engine.json and the OS reparents the child when the CLI process ends. */
  if (process.env.YSR_ENGINE_UNREF === "1") {
    proc.unref();
  }

  if (proc.pid) {
    writePersisted({
      pid: proc.pid,
      modelId,
      modelPath,
      binary,
      port,
      contextSize: exact.contextSize,
      nGpuLayers: state.nGpuLayers ?? undefined,
      nLayers: state.nLayers ?? undefined,
      fitless: plan.fitless,
      flashAttn: state.flashAttn,
      speculative: state.speculative,
      draftModel: state.draftModel,
      mmprojPath: state.mmprojPath,
      lastActivityAt: Date.now(),
    });
  }

  const healthTimeoutMs = Math.max(
    30_000,
    Number(process.env.YSR_HEALTH_TIMEOUT_MS || 180_000),
  );
  const ok = await waitHealthy(healthTimeoutMs);
  if (!ok) {
    const tried = [...(opts?._triedCtx ?? []), exact.contextSize];
    await stopEngine();
    const logPath = path.join(ysrHome(), "logs", "engine.log");
    let logTail = "";
    try {
      if (fs.existsSync(logPath)) {
        const raw = fs.readFileSync(logPath, "utf8");
        logTail = raw.slice(Math.max(0, raw.length - 12_000));
      }
    } catch {
      /* ignore */
    }
    const fatalLoad = fatalEngineLoadErrorFromLog(logTail);
    if (fatalLoad) {
      try {
        fs.appendFileSync(
          logPath,
          `fatal-load: skip ctx step-down — ${fatalLoad}\n`,
        );
      } catch {
        /* ignore */
      }
      if (
        !opts?._engineReleaseRetried &&
        engineAutoUpdateEnabled() &&
        (isUnknownArchitectureLoadError(fatalLoad) ||
          isUnknownArchitectureLoadError(logTail) ||
          binaryTooOldForArch(binary, archHint))
      ) {
        try {
          const healed = await ensureEngineFromRelease({ force: true });
          process.env.YSR_LLAMA_SERVER = healed.path;
          fs.appendFileSync(
            logPath,
            `engine-release: retry after CDN install → ${healed.path}\n`,
          );
          return ensureEngineModel(modelIdOrPath, {
            ...opts,
            _engineReleaseRetried: true,
          });
        } catch (e) {
          fs.appendFileSync(
            logPath,
            `engine-release: heal failed: ${e instanceof Error ? e.message : String(e)}\n`,
          );
        }
      }
      return {
        ...getEngineStatus(),
        running: false,
        error: fatalLoad,
        speculative: speculativeOn,
        draftModel: spec.useDraft ? draftPath || null : null,
      };
    }
    const ensureStarted =
      opts?._ensureStartedAt ?? Date.now();
    const stepCount = (opts?._stepDownCount ?? 0) + 1;
    // Dense ladder below the agent preference (65k) needs more than 2 rungs
    // (e.g. 65k→61k→57k→53k→49k). Wall clock still caps total ensure time.
    const maxSteps = Math.max(
      1,
      Number(process.env.YSR_CTX_STEP_DOWN_MAX || 12),
    );
    const wallMs = Math.max(
      60_000,
      Number(process.env.YSR_ENSURE_WALL_MS || 300_000),
    );
    const wallExceeded = Date.now() - ensureStarted >= wallMs;
    // Physical floor (8k) — not the 65k agent preference — so hosts that only
    // health ~49k can still land a viable window.
    const ladder =
      opts?._ladder ??
      (process.env.YSR_CTX_STEP_DOWN === "0"
        ? [exact.contextSize]
        : buildContextStepDownLadder(exact.contextSize, PHYSICAL_CTX_FLOOR));
    const next = ladder.find((c) => c < exact.contextSize);
    const canStep =
      next != null &&
      process.env.YSR_CTX_STEP_DOWN !== "0" &&
      stepCount <= maxSteps &&
      !wallExceeded;
    if (canStep) {
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `step-down: health failed at ctx=${exact.contextSize} → retry ctxCap=${next} ` +
          `(step ${stepCount}/${maxSteps}, ladder ${ladder.join("→")})\n`,
      );
      return ensureEngineModel(modelIdOrPath, {
        ...opts,
        ctxCap: next,
        _triedCtx: tried,
        _ladder: ladder,
        _ensureStartedAt: ensureStarted,
        _stepDownCount: stepCount,
      });
    }
    const reason = wallExceeded
      ? `wall clock ${wallMs}ms exceeded`
      : stepCount > maxSteps
        ? `max step-downs (${maxSteps}) reached`
        : "no lower ctx in ladder";
    const err =
      `Engine llama-server listened but never answered /health ` +
      `(tried ctx ${tried.join("→")}; ${reason}). ` +
      `Transport=${engineUseUnixSocket() ? `uds:${engineSocketPath()}` : `tcp:${enginePort()}`}. ` +
      `See ~/.yodia-smart-router/logs/engine.log`;
    return {
      ...getEngineStatus(),
      error: err,
      speculative: speculativeOn,
      draftModel: spec.useDraft ? draftPath || null : null,
    };
  }

  /* First-token warmup (LMS/Ollama-like) — skip with YSR_WARMUP=0 */
  if (process.env.YSR_WARMUP !== "0") {
    const warmMs =
      plan.computeMode === "cpu" || cpuOnly
        ? Number(process.env.YSR_WARMUP_TIMEOUT_MS || 600_000)
        : Number(process.env.YSR_WARMUP_TIMEOUT_MS || 180_000);
    const warmBody = JSON.stringify({
      model: modelId,
      messages: [{ role: "user", content: "hi" }],
      max_tokens: 1,
      temperature: 0,
      stream: false,
    });
    try {
      await engineHttpRequest("/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: warmBody,
        timeoutMs: Math.min(warmMs, 120_000),
      });
      state.warmed = true;
    } catch (err) {
      fs.appendFileSync(
        path.join(ysrHome(), "logs", "engine.log"),
        `warmup error: ${err instanceof Error ? err.message : String(err)}\n`,
      );
    }
  }

  /* Peer → owned cache after first successful load (disk-capacity gated). */
  adoptOwnedAfterSuccessfulLoad(model);

  return {
    ...getEngineStatus(),
    speculative: speculativeOn,
    draftModel: spec.useDraft ? draftPath || null : null,
    warmed: state.warmed,
  };
}

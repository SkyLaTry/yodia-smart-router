/**
 * Idle unload + exclusive single-resident Engine (one llama-server at a time).
 */
import {
  adoptEngineIfRunning,
  ensureEngineModel,
  getEngineStatus,
  readPersistedEngineActivity,
  stopEngine,
  touchPersistedEngineActivity,
  type EngineStatus,
} from "./engineRuntime.js";

let lastUsedMs = 0;
let idleTimer: ReturnType<typeof setInterval> | null = null;
let loadLock: Promise<unknown> = Promise.resolve();
let engineRequestsInFlight = 0;

/** Default idle unload window (10 minutes). Override with `YSR_IDLE_UNLOAD_SEC`. */
export const DEFAULT_IDLE_UNLOAD_SEC = 600;

export function touchEngineActivity(): void {
  lastUsedMs = Date.now();
  touchPersistedEngineActivity(lastUsedMs);
}

/** Restore idle TTL baseline after router restart or adopt. */
export function syncEngineActivityBaseline(): void {
  if (lastUsedMs > 0) return;
  const disk = readPersistedEngineActivity();
  if (disk) {
    lastUsedMs = disk;
    return;
  }
  if (getEngineStatus().running) {
    lastUsedMs = Date.now();
    touchPersistedEngineActivity(lastUsedMs);
  }
}

export function beginEngineRequest(): void {
  engineRequestsInFlight += 1;
  touchEngineActivity();
}

export function endEngineRequest(): void {
  engineRequestsInFlight = Math.max(0, engineRequestsInFlight - 1);
  if (engineRequestsInFlight === 0) touchEngineActivity();
}

export function engineRequestCount(): number {
  return engineRequestsInFlight;
}

export function getIdleUnloadSec(): number {
  const n = Number(
    process.env.YSR_IDLE_UNLOAD_SEC ?? String(DEFAULT_IDLE_UNLOAD_SEC),
  );
  return Number.isFinite(n) && n >= 0 ? n : DEFAULT_IDLE_UNLOAD_SEC;
}

export function idleMsRemaining(): number | null {
  const ttl = getIdleUnloadSec();
  if (ttl <= 0) return null;
  syncEngineActivityBaseline();
  if (!lastUsedMs) return null;
  const left = ttl * 1000 - (Date.now() - lastUsedMs);
  return left > 0 ? left : 0;
}

/** Serialize load/unload so harnesses cannot race two residents. */
export async function withEngineLock<T>(fn: () => Promise<T>): Promise<T> {
  const prev = loadLock;
  let release!: () => void;
  loadLock = new Promise<void>((r) => {
    release = r;
  });
  await prev.catch(() => undefined);
  try {
    return await fn();
  } finally {
    release();
  }
}

export async function loadEngineModel(
  modelIdOrPath: string,
  opts?: {
    contextSize?: number;
    qualityMode?: "verified" | "calibrated" | "turbo_research";
  },
): Promise<EngineStatus> {
  return withEngineLock(async () => {
    const st = await ensureEngineModel(modelIdOrPath, opts);
    if (st.running) touchEngineActivity();
    return st;
  });
}

export async function unloadEngine(reason = "manual"): Promise<EngineStatus> {
  return withEngineLock(async () => {
    await stopEngine();
    lastUsedMs = 0;
    const st = getEngineStatus();
    return { ...st, error: reason === "manual" ? undefined : `unloaded:${reason}` };
  });
}

export function startIdleUnloadWatcher(): void {
  if (idleTimer) return;
  idleTimer = setInterval(() => {
    void (async () => {
      const ttl = getIdleUnloadSec();
      if (ttl <= 0) return;
      if (engineRequestsInFlight > 0) return;
      if (!lastUsedMs && !getEngineStatus().running) return;
      await withEngineLock(async () => {
        const curTtl = getIdleUnloadSec();
        if (curTtl <= 0) return;
        await adoptEngineIfRunning();
        syncEngineActivityBaseline();
        const st = getEngineStatus();
        if (!st.running || !lastUsedMs) return;
        if (engineRequestsInFlight > 0) return;
        if (Date.now() - lastUsedMs < curTtl * 1000) return;
        await stopEngine();
        lastUsedMs = 0;
      });
    })();
  }, 15_000);
  /* Don't keep process alive solely for the timer if nothing else is */
  if (typeof idleTimer === "object" && idleTimer && "unref" in idleTimer) {
    (idleTimer as NodeJS.Timeout).unref();
  }
}

export function stopIdleUnloadWatcher(): void {
  if (idleTimer) {
    clearInterval(idleTimer);
    idleTimer = null;
  }
}

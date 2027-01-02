import type { DiscoveredModel, LocalStore } from "./types.js";
import {
  catalogAsDiscovered,
  findCatalogModel,
  readCatalog,
} from "./catalog.js";
import {
  importAppDataGgufs,
  importLmStudioModels,
  importMagnitudeModels,
  lmStudioModelsRoot,
  magnitudeModelsRoot,
} from "./lmsImport.js";
import { importOllamaModels, ollamaRoot } from "./ollamaImport.js";
import { localAwareFetch } from "./localFetch.js";
import { catalogPath } from "./paths.js";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const DEFAULT_ENDPOINTS: Array<{
  store: LocalStore;
  baseUrl: string;
  port: number;
}> = [
  { store: "lm_studio", baseUrl: "http://127.0.0.1:1234/v1", port: 1234 },
  { store: "ollama", baseUrl: "http://127.0.0.1:11434/v1", port: 11434 },
  { store: "llama_cpp", baseUrl: "http://127.0.0.1:8080/v1", port: 8080 },
  /* TurboQuant: optional OpenAI-compat peer if a TQ server is running.
   * Not a first-class Engine backend — discovery only (no spawn/KV wire). */
  { store: "turboquant", baseUrl: "http://127.0.0.1:8090/v1", port: 8090 },
];

async function fetchModels(
  baseUrl: string,
  store: LocalStore,
  timeoutMs = 1500,
): Promise<DiscoveredModel[]> {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await localAwareFetch(`${baseUrl}/models`, {
      signal: ctrl.signal,
    });
    if (!res.ok) return [];
    const body = (await res.json()) as {
      data?: Array<{ id?: string; name?: string }>;
    };
    const rows = Array.isArray(body.data) ? body.data : [];
    return rows
      .map((r) => {
        const id = String(r.id || r.name || "").trim();
        if (!id) return null;
        return {
          id,
          name: String(r.name || id),
          store,
          baseUrl,
          virtualId: `local/${store}/${id}`,
        } satisfies DiscoveredModel;
      })
      .filter((x): x is DiscoveredModel => Boolean(x));
  } catch {
    return [];
  } finally {
    clearTimeout(t);
  }
}

/** Enrich Ollama peers via native /api/tags (size, etc.). */
async function discoverOllamaNative(
  timeoutMs = 1500,
): Promise<DiscoveredModel[]> {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await localAwareFetch("http://127.0.0.1:11434/api/tags", {
      signal: ctrl.signal,
    });
    if (!res.ok) return [];
    const body = (await res.json()) as {
      models?: Array<{ name?: string; model?: string; size?: number }>;
    };
    const rows = Array.isArray(body.models) ? body.models : [];
    return rows
      .map((r) => {
        const id = String(r.name || r.model || "").trim();
        if (!id) return null;
        const row: DiscoveredModel = {
          id,
          name: id,
          store: "ollama",
          baseUrl: "http://127.0.0.1:11434/v1",
          virtualId: `local/ollama/${id}`,
        };
        return row;
      })
      .filter((x): x is DiscoveredModel => Boolean(x));
  } catch {
    return [];
  } finally {
    clearTimeout(t);
  }
}

export { ollamaRoot as ollamaModelsRoot } from "./ollamaImport.js";

let discoverCache: { at: number; models: DiscoveredModel[] } | null = null;

function discoverTtlMs(): number {
  const n = Number(process.env.YSR_DISCOVER_TTL_MS || 15_000);
  return Number.isFinite(n) && n >= 0 ? n : 15_000;
}

/** Drop cached peer/catalog discovery (e.g. after catalog import). */
export function invalidateDiscoverCache(): void {
  discoverCache = null;
}

let lastPeerDiskScanAt = 0;

function peerDiskScanTtlMs(): number {
  const n = Number(process.env.YSR_PEER_SCAN_TTL_MS || 60_000);
  return Number.isFinite(n) && n >= 0 ? n : 60_000;
}

function mtimeMs(p: string): number {
  try {
    return fs.statSync(p).mtimeMs;
  } catch {
    return 0;
  }
}

/** Newest mtime under a peer root (shallow + one level for LMS org folders). */
function newestPeerStoreMtimeMs(root: string, maxDepth = 3): number {
  if (!fs.existsSync(root)) return 0;
  let newest = mtimeMs(root);
  const walk = (dir: string, depth: number): void => {
    if (depth < 0) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      // Hidden dirs are app-internal (Magnitude `.locks` quarantine, LMS
      // `.internal`) — their churn must not force peer rescans or register.
      if (e.name.startsWith(".")) continue;
      const p = path.join(dir, e.name);
      if (e.isDirectory()) {
        newest = Math.max(newest, mtimeMs(p));
        walk(p, depth - 1);
      } else if (e.isFile() && e.name.toLowerCase().endsWith(".gguf")) {
        newest = Math.max(newest, mtimeMs(p));
      }
    }
  };
  walk(root, maxDepth);
  return newest;
}

function appDataGgufRoots(): string[] {
  const home = os.homedir();
  const roots = [
    path.join(home, ".local", "share", "com.yodiav2.desktop", "models", "gguf"),
  ];
  const envApp = (process.env.YODIA_APP_DATA || "").trim();
  if (envApp) roots.push(path.join(envApp, "models", "gguf"));
  return roots;
}

/**
 * True when a peer warehouse looks newer than `catalog.json` — forces a rescan
 * even inside the TTL so freshly downloaded LMS/Ollama GGUFs show up on the
 * next `/v1/models` without waiting a full minute (and without spawning peers).
 */
export function peerStoresLikelyChanged(): boolean {
  const catalogMt = mtimeMs(catalogPath());
  if (catalogMt <= 0) return true;
  const roots: string[] = [];
  if (process.env.YSR_SCAN_LMS !== "0") roots.push(lmStudioModelsRoot());
  if (process.env.YSR_SCAN_MAGNITUDE !== "0")
    roots.push(magnitudeModelsRoot());
  if (process.env.YSR_SCAN_OLLAMA !== "0") roots.push(ollamaRoot());
  if (process.env.YSR_SCAN_APPDATA !== "0") roots.push(...appDataGgufRoots());
  for (const root of roots) {
    if (newestPeerStoreMtimeMs(root) > catalogMt + 500) return true;
  }
  return false;
}

/**
 * Register GGUFs already on disk from other local engines. Nothing is copied —
 * the catalog stores the original path so a model pulled by LM Studio, Ollama,
 * or Yodia AppData is loadable here without a second download. Those apps do
 * not need to be running, and we never spawn their inference binaries.
 *
 * Throttled (default 60s) so `/v1/models` stays hot under boot storms.
 * Automatically forces a scan when peer stores look newer than catalog.json.
 * `YSR_SCAN_PEERS=0` disables; per-root: `YSR_SCAN_LMS=0` /
 * `YSR_SCAN_MAGNITUDE=0` / `YSR_SCAN_OLLAMA=0` / `YSR_SCAN_APPDATA=0`.
 * Force with `{ force: true }` on serve start.
 */
export function scanPeerModelStores(opts?: { force?: boolean }): number {
  if (process.env.YSR_SCAN_PEERS === "0") return 0;
  const ttl = peerDiskScanTtlMs();
  const now = Date.now();
  const force = Boolean(opts?.force) || peerStoresLikelyChanged();
  if (!force && ttl > 0 && now - lastPeerDiskScanAt < ttl) {
    return 0;
  }
  lastPeerDiskScanAt = now;

  let touched = 0;
  /* Prefer AppData / curated paths for bare catalog ids, then peers. */
  if (process.env.YSR_SCAN_APPDATA !== "0") {
    try {
      touched += importAppDataGgufs().length;
    } catch {
      /* non-fatal */
    }
  }
  if (process.env.YSR_SCAN_LMS !== "0" && fs.existsSync(lmStudioModelsRoot())) {
    try {
      touched += importLmStudioModels().length;
    } catch {
      /* non-fatal */
    }
  }
  if (
    process.env.YSR_SCAN_MAGNITUDE !== "0" &&
    fs.existsSync(magnitudeModelsRoot())
  ) {
    try {
      touched += importMagnitudeModels().length;
    } catch {
      /* non-fatal */
    }
  }
  if (process.env.YSR_SCAN_OLLAMA !== "0" && fs.existsSync(ollamaRoot())) {
    try {
      touched += importOllamaModels().length;
    } catch {
      /* non-fatal */
    }
  }
  if (touched > 0) invalidateDiscoverCache();
  return touched;
}

export type PeerHealth = {
  store: LocalStore;
  baseUrl: string;
  reachable: boolean;
  modelCount: number;
  note?: string;
};

export async function probePeerHealth(): Promise<PeerHealth[]> {
  const out: PeerHealth[] = [];
  for (const e of DEFAULT_ENDPOINTS) {
    const models = await fetchModels(e.baseUrl, e.store, 800);
    let note: string | undefined;
    if (e.store === "turboquant") {
      note = models.length
        ? "optional OpenAI-compat peer (no Engine KV integration)"
        : "Engine does not spawn TurboQuant";
    }
    out.push({
      store: e.store,
      baseUrl: e.baseUrl,
      reachable: models.length > 0,
      modelCount: models.length,
      note,
    });
  }
  const ollamaNative = await discoverOllamaNative(800);
  const ollama = out.find((p) => p.store === "ollama");
  if (ollama && ollamaNative.length > ollama.modelCount) {
    ollama.modelCount = ollamaNative.length;
    ollama.reachable = true;
    ollama.note = "enriched via /api/tags";
  }
  return out;
}

/**
 * Discover models from LMS/Ollama/llama/TQ **and** Engine's own local catalog
 * (~/.yodia-smart-router/models). Engine works without LMS/Ollama installed.
 */
async function discoverLocalModelsUncached(opts?: {
  engineCacheModels?: DiscoveredModel[];
}): Promise<DiscoveredModel[]> {
  scanPeerModelStores();

  const batches = await Promise.all(
    DEFAULT_ENDPOINTS.map((e) => fetchModels(e.baseUrl, e.store)),
  );
  const out = batches.flat();

  /* Dedupe + enrich Ollama from native API */
  const ollamaNative = await discoverOllamaNative();
  const have = new Set(out.map((m) => `${m.store}:${m.id}`));
  for (const m of ollamaNative) {
    const k = `${m.store}:${m.id}`;
    if (!have.has(k)) {
      out.push(m);
      have.add(k);
    }
  }

  const engineModels = catalogAsDiscovered();
  out.push(...engineModels);
  for (const m of opts?.engineCacheModels || []) {
    out.push({
      ...m,
      store: "engine",
      virtualId: m.virtualId || `engine/${m.id}`,
    });
  }
  return out;
}

/** Catalog discovery — skips peer HTTP probes (EVO `engine/…` hot path).
 * Still runs a throttled on-disk peer warehouse scan so LMS/Ollama/AppData
 * GGUFs appear as `engine/…` without those apps running. */
export function discoverCatalogModels(opts?: {
  engineCacheModels?: DiscoveredModel[];
}): DiscoveredModel[] {
  scanPeerModelStores();
  const out = [...catalogAsDiscovered()];
  for (const m of opts?.engineCacheModels || []) {
    out.push({
      ...m,
      store: "engine",
      virtualId: m.virtualId || `engine/${m.id}`,
    });
  }
  return out;
}

export async function discoverLocalModels(opts?: {
  engineCacheModels?: DiscoveredModel[];
  /** Skip peer probes when the request already names a catalog model. */
  catalogOnly?: boolean;
}): Promise<DiscoveredModel[]> {
  if (opts?.catalogOnly) {
    return discoverCatalogModels(opts);
  }
  const ttl = discoverTtlMs();
  const now = Date.now();
  if (discoverCache && ttl > 0 && now - discoverCache.at < ttl) {
    return discoverCache.models;
  }
  const out = await discoverLocalModelsUncached(opts);
  if (ttl > 0) discoverCache = { at: now, models: out };
  return out;
}

/** True when routing can resolve from the Engine catalog alone. */
export function isExplicitCatalogRequest(requestedModel: string): boolean {
  const want = requestedModel.trim();
  if (!want || want === "auto" || want === "ysr/auto") return false;
  if (/^engine\//i.test(want)) return true;
  if (/^local\/engine\//i.test(want)) return true;
  return Boolean(findCatalogModel(want));
}

export function resolveUpstream(
  models: DiscoveredModel[],
  requestedModel: string,
): DiscoveredModel | null {
  const want = requestedModel.trim();
  if (!want || want === "auto" || want === "ysr/auto") {
    const engines = models.filter((m) => m.store === "engine");
    const cat = readCatalog();
    const nonDraft = engines.filter((m) => {
      const row = findCatalogModel(m.id);
      return row?.role !== "draft";
    });
    const pool = nonDraft.length ? nonDraft : engines;
    if (pool.length) {
      /* Prefer the largest non-draft engine weights — model-agnostic. */
      pool.sort((a, b) => {
        const ba = findCatalogModel(a.id)?.bytes || 0;
        const bb = findCatalogModel(b.id)?.bytes || 0;
        return bb - ba;
      });
      return pool[0] || null;
    }
    void cat;
    return models[0] || null;
  }
  const byVirtual = models.find((m) => m.virtualId === want);
  if (byVirtual) return byVirtual;
  const byId = models.find((m) => m.id === want || m.name === want);
  if (byId) return byId;
  const enginePref = /^engine\/(.+)$/.exec(want);
  if (enginePref) {
    return (
      models.find(
        (x) =>
          x.store === "engine" &&
          (x.id === enginePref[1] || x.name === enginePref[1]),
      ) || null
    );
  }
  const m = /^local\/([^/]+)\/(.+)$/.exec(want);
  if (m) {
    return (
      models.find(
        (x) => x.store === m[1] && (x.id === m[2] || x.name === m[2]),
      ) || null
    );
  }
  return null;
}

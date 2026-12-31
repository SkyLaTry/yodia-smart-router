import fs from "node:fs";
import path from "node:path";
import { catalogPath, ensureYsrDirs, modelsDir } from "./paths.js";
import type { DiscoveredModel } from "./types.js";
import { engineBaseUrl } from "./paths.js";
import { readGgufMeta } from "./gguf.js";
import { resolveModelMaxCtx } from "./contextPlan.js";
import {
  findPeerGgufByStem,
  findSiblingMmproj,
  isMmprojGgufName,
} from "./lmsImport.js";

export type CatalogModel = {
  id: string;
  name: string;
  path: string;
  source_url?: string;
  bytes?: number;
  installed_at: string;
  context_length?: number;
  /** Speculative draft vs primary ExactPath target */
  role?: "target" | "draft";
  /** Optional multimodal projector (LMS vision models) */
  mmproj_path?: string;
  /**
   * True when `path` lives under YSR `models/` (owned cache).
   * Peer LMS/Ollama/AppData registrations stay false/undefined until adopted.
   */
  owned?: boolean;
  /** Original peer path after a successful adopt-into-owned-cache copy. */
  peer_source_path?: string;
};

/** True when absolute path is under the YSR models directory. */
export function isOwnedModelPath(p: string): boolean {
  if (!p) return false;
  const root = path.resolve(modelsDir());
  const abs = path.resolve(p);
  return abs === root || abs.startsWith(root + path.sep);
}

export type Catalog = { models: CatalogModel[] };

export function readCatalog(): Catalog {
  ensureYsrDirs();
  const p = catalogPath();
  if (!fs.existsSync(p)) return { models: [] };
  try {
    const raw = JSON.parse(fs.readFileSync(p, "utf8")) as Catalog;
    if (!Array.isArray(raw.models)) return { models: [] };
    return {
      models: raw.models.filter(
        (m) => m && typeof m.id === "string" && typeof m.path === "string",
      ),
    };
  } catch {
    return { models: [] };
  }
}

export function writeCatalog(cat: Catalog): void {
  ensureYsrDirs();
  fs.writeFileSync(catalogPath(), JSON.stringify(cat, null, 2) + "\n");
}

export function upsertCatalogModel(row: CatalogModel): Catalog {
  const cat = readCatalog();
  const i = cat.models.findIndex((m) => m.id === row.id);
  if (i >= 0) cat.models[i] = row;
  else cat.models.push(row);
  writeCatalog(cat);
  return cat;
}

export function removeCatalogModel(id: string): boolean {
  const want = normalizeCatalogId(id);
  const cat = readCatalog();
  const next = cat.models.filter((m) => m.id !== want);
  if (next.length === cat.models.length) return false;
  writeCatalog({ models: next });
  return true;
}

/**
 * Catalog rows store bare ids (GGUF stem). OpenAI / Yodia chat ids are
 * `engine/<id>` (and sometimes `local/engine/<id>` or Hub `ysr:<id>`).
 * Normalize before lookup.
 */
export function normalizeCatalogId(id: string): string {
  let s = id.trim();
  if (!s) return "";
  for (let i = 0; i < 8; i++) {
    const prev = s;
    s = s.replace(/^local\//i, "");
    if (/^engine\//i.test(s)) s = s.slice("engine/".length);
    if (/^ysr:/i.test(s)) s = s.slice("ysr:".length);
    s = s.trim();
    if (s === prev) break;
  }
  return s;
}

export function findCatalogModel(id: string): CatalogModel | null {
  const want = normalizeCatalogId(id);
  if (!want) return null;
  const rows = readCatalog().models;
  const exact = rows.find((m) => m.id === want);
  if (exact) return exact;
  /* Clean stem request for a split-GGUF family: resolve to its primary row. */
  const stem = splitPartStem(want);
  if (stem !== want) {
    const family = rows.filter((m) => splitPartStem(m.id) === stem);
    if (family.length) return preferPrimaryCatalogModels(family)[0] ?? null;
  }
  return null;
}

/**
 * Drop catalog rows whose weights are gone and cannot be healed onto a live
 * twin / peer stem. Also drops mmproj GGUFs wrongly registered as chat models.
 * Called from listings so YSR never offers dead / projector-only rows.
 */
export function pruneMissingCatalogModels(): number {
  const before = readCatalog().models.map((m) => m.id);
  let removed = 0;
  for (const id of before) {
    const row = findCatalogModel(id);
    if (!row) continue;
    if (isMmprojGgufName(row.path) || isMmprojGgufName(row.id)) {
      removeCatalogModel(id);
      removed += 1;
      continue;
    }
    if (row.path && fs.existsSync(row.path)) {
      let next = row;
      if (row.owned == null && isOwnedModelPath(row.path)) {
        next = { ...next, owned: true };
      }
      /* Attach sibling projector as metadata — never as its own catalog row. */
      if (!next.mmproj_path) {
        const mm = findSiblingMmproj(next.path);
        if (mm) next = { ...next, mmproj_path: mm };
      }
      if (next !== row) upsertCatalogModel(next);
      continue;
    }
    const healed = resolveCatalogModel(id);
    if (!healed || !fs.existsSync(healed.path)) removed += 1;
  }
  return removed;
}

/**
 * Resolve a catalog model to a path that exists on disk.
 * After a Yodia factory reset, AppData GGUF rows disappear but catalog rows and
 * LMS/Ollama peer imports often remain — heal the primary id onto a live twin.
 * When nothing live remains, the stale catalog row is removed (not offered).
 */
export function resolveCatalogModel(id: string): CatalogModel | null {
  const want = normalizeCatalogId(id);
  if (!want) return null;
  const cat = readCatalog();
  const primary = cat.models.find((m) => m.id === want) || null;
  if (primary && fs.existsSync(primary.path)) {
    if (primary.owned == null && isOwnedModelPath(primary.path)) {
      const marked = { ...primary, owned: true };
      upsertCatalogModel(marked);
      return marked;
    }
    return primary;
  }

  if (fs.existsSync(want)) {
    const absWant = path.resolve(want);
    const byPath = cat.models.find(
      (m) => m.path && path.resolve(m.path) === absWant,
    );
    if (byPath) return byPath;
  }

  const stem = want.replace(/-lms$/i, "").replace(/-ollama$/i, "");
  const wantStem = splitPartStem(stem);
  const liveTwins = cat.models.filter((m) => {
    if (!m.path || !fs.existsSync(m.path)) return false;
    const idStem = m.id.replace(/-lms$/i, "").replace(/-ollama$/i, "");
    const base = path.basename(m.path, ".gguf");
    return (
      m.id === want ||
      idStem === stem ||
      base === stem ||
      base === want ||
      base.replace(/-lms$/i, "") === stem ||
      splitPartStem(idStem) === wantStem ||
      splitPartStem(base) === wantStem
    );
  });
  const twin = liveTwins[0];
  if (!twin) {
    /* Last resort: scan LMS / AppData / YSR models for the same stem. */
    const peerPath = findPeerGgufByStem(stem);
    if (!peerPath) {
      if (primary) removeCatalogModel(want);
      return null;
    }
    const st = fs.statSync(peerPath);
    const healed: CatalogModel = {
      id: want,
      name: primary?.name || want,
      path: peerPath,
      bytes: st.size,
      installed_at: primary?.installed_at || new Date().toISOString(),
      context_length: primary?.context_length,
      role: primary?.role || "target",
      source_url: primary?.source_url || `file://${peerPath}`,
      mmproj_path: primary?.mmproj_path,
      owned: isOwnedModelPath(peerPath),
      peer_source_path: primary?.peer_source_path,
    };
    upsertCatalogModel(healed);
    return healed;
  }

  if (primary) {
    const healed: CatalogModel = {
      ...primary,
      path: twin.path,
      bytes: twin.bytes ?? primary.bytes,
      context_length: twin.context_length ?? primary.context_length,
      mmproj_path: twin.mmproj_path ?? primary.mmproj_path,
      owned: twin.owned ?? isOwnedModelPath(twin.path),
    };
    upsertCatalogModel(healed);
    return healed;
  }

  /* Requested bare id missing entirely — alias the live peer under that id. */
  const aliased: CatalogModel = {
    ...twin,
    id: want,
    name: twin.name || want,
  };
  upsertCatalogModel(aliased);
  return aliased;
}

/** Refresh context_length / bytes from GGUF for an existing catalog row. */
export function refreshCatalogModelMeta(row: CatalogModel): CatalogModel {
  if (!fs.existsSync(row.path)) return row;
  try {
    const meta = readGgufMeta(row.path);
    const st = fs.statSync(row.path);
    const next: CatalogModel = {
      ...row,
      bytes: st.size,
      context_length: meta.contextLength || row.context_length,
    };
    if (
      next.context_length !== row.context_length ||
      next.bytes !== row.bytes
    ) {
      upsertCatalogModel(next);
    }
    return next;
  } catch {
    return row;
  }
}

/** Scan models dir for .gguf not yet in catalog and register them. */
export function scanAndRegisterGgufs(): CatalogModel[] {
  ensureYsrDirs();
  const dir = modelsDir();
  const cat = readCatalog();
  const known = new Set(cat.models.map((m) => path.resolve(m.path)));
  const added: CatalogModel[] = [];
  for (const name of fs.readdirSync(dir)) {
    if (!name.toLowerCase().endsWith(".gguf")) continue;
    if (isMmprojGgufName(name)) continue;
    const full = path.resolve(dir, name);
    if (known.has(full)) continue;
    const id = name.replace(/\.gguf$/i, "");
    const st = fs.statSync(full);
    let context_length: number | undefined;
    try {
      context_length = readGgufMeta(full).contextLength;
    } catch {
      /* optional */
    }
    const row: CatalogModel = {
      id,
      name: id,
      path: full,
      bytes: st.size,
      installed_at: new Date().toISOString(),
      context_length,
      owned: true,
    };
    upsertCatalogModel(row);
    added.push(row);
  }
  /* Refresh meta on existing rows so context_length tracks GGUF (not stale 8k). */
  for (const m of readCatalog().models) {
    refreshCatalogModelMeta(m);
  }
  return added;
}

/**
 * Peer import collision ids (`-lms` / `-ollama` / …) stay in catalog.json for
 * path healing, but `/v1/models` should not list the same stem twice. Prefer
 * the non-suffixed id when both exist.
 */
const PEER_COLLISION_SUFFIX_RE = /-(lms|ollama|app|peer)$/i;
/** llama.cpp split GGUF parts: `-00001-of-00002` … `-00002-of-00002`. */
const SPLIT_PART_RE = /-\d{5}-of-\d{5}$/i;

export function catalogIdStem(id: string): string {
  return normalizeCatalogId(id).replace(PEER_COLLISION_SUFFIX_RE, "");
}

/** Stable stem for a split-GGUF family (part suffix removed). */
export function splitPartStem(id: string): string {
  return normalizeCatalogId(id).replace(SPLIT_PART_RE, "");
}

/** Part index of a split GGUF id; 0 when the id is not a split part. */
export function splitPartIndex(id: string): number {
  const m = /-(\d{5})-of-\d{5}$/i.exec(normalizeCatalogId(id));
  return m ? Number(m[1]) : 0;
}

export function isPeerCollisionCatalogId(id: string): boolean {
  return PEER_COLLISION_SUFFIX_RE.test(normalizeCatalogId(id));
}

/** Advertise-only filter — does not delete catalog rows. */
export function preferPrimaryCatalogModels<T extends { id: string }>(
  rows: readonly T[],
): T[] {
  const winnerByStem = new Map<string, T>();
  const better = (a: T, b: T): T => {
    // Non-peer rows win; among split parts the lowest part index wins
    // (llama.cpp loads a family from its first part).
    const peerA = isPeerCollisionCatalogId(a.id) ? 1 : 0;
    const peerB = isPeerCollisionCatalogId(b.id) ? 1 : 0;
    if (peerA !== peerB) return peerA < peerB ? a : b;
    const partA = splitPartIndex(a.id);
    const partB = splitPartIndex(b.id);
    if (partA !== partB) return partA < partB ? a : b;
    return a;
  };
  for (const row of rows) {
    const stem = catalogIdStem(splitPartStem(row.id));
    const existing = winnerByStem.get(stem);
    if (!existing) {
      winnerByStem.set(stem, row);
      continue;
    }
    winnerByStem.set(stem, better(existing, row));
  }
  const emitted = new Set<string>();
  const out: T[] = [];
  for (const row of rows) {
    const winner = winnerByStem.get(catalogIdStem(splitPartStem(row.id)));
    if (!winner || emitted.has(winner.id) || winner.id !== row.id) continue;
    out.push(winner);
    emitted.add(winner.id);
  }
  return out;
}

export function catalogAsDiscovered(): DiscoveredModel[] {
  scanAndRegisterGgufs();
  pruneMissingCatalogModels();
  const out: DiscoveredModel[] = [];
  for (const m of preferPrimaryCatalogModels(readCatalog().models)) {
    const resolved = resolveCatalogModel(m.id);
    if (!resolved || !fs.existsSync(resolved.path)) continue;
    const refreshed = refreshCatalogModelMeta(resolved);
    const stem = splitPartStem(refreshed.id);
    out.push({
      id: stem,
      name: splitPartStem(refreshed.name || stem),
      store: "engine" as const,
      baseUrl: engineBaseUrl(),
      virtualId: `engine/${stem}`,
      contextLength: resolveModelMaxCtx(refreshed.context_length),
      localPath: refreshed.path,
    });
  }
  return out;
}

export function slugFromUrl(url: string): string {
  try {
    const u = new URL(url);
    const base = path.basename(u.pathname).replace(/\.gguf$/i, "");
    return (base || "model").replace(/[^a-zA-Z0-9._-]+/g, "-").slice(0, 120);
  } catch {
    return `model-${Date.now()}`;
  }
}

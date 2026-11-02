import fs from "node:fs";
import path from "node:path";
import { catalogPath, ensureYsrDirs, modelsDir } from "./paths.js";
import type { DiscoveredModel } from "./types.js";
import { engineBaseUrl } from "./paths.js";
import { readGgufMeta } from "./gguf.js";
import { resolveModelMaxCtx } from "./contextPlan.js";
import { findPeerGgufByStem } from "./lmsImport.js";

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
};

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
  s = s.replace(/^local\//i, "");
  if (/^engine\//i.test(s)) s = s.slice("engine/".length);
  if (/^ysr:/i.test(s)) s = s.slice("ysr:".length);
  return s.trim();
}

export function findCatalogModel(id: string): CatalogModel | null {
  const want = normalizeCatalogId(id);
  if (!want) return null;
  return readCatalog().models.find((m) => m.id === want) || null;
}

/**
 * Resolve a catalog model to a path that exists on disk.
 * After a Yodia factory reset, AppData GGUFs disappear but catalog rows and
 * LMS/Ollama peer imports often remain — heal the primary id onto a live twin.
 */
export function resolveCatalogModel(id: string): CatalogModel | null {
  const want = normalizeCatalogId(id);
  if (!want) return null;
  const cat = readCatalog();
  const primary = cat.models.find((m) => m.id === want) || null;
  if (primary && fs.existsSync(primary.path)) return primary;

  const stem = want.replace(/-lms$/i, "").replace(/-ollama$/i, "");
  const liveTwins = cat.models.filter((m) => {
    if (!m.path || !fs.existsSync(m.path)) return false;
    const idStem = m.id.replace(/-lms$/i, "").replace(/-ollama$/i, "");
    const base = path.basename(m.path, ".gguf");
    return (
      m.id === want ||
      idStem === stem ||
      base === stem ||
      base === want ||
      base.replace(/-lms$/i, "") === stem
    );
  });
  const twin = liveTwins[0];
  if (!twin) {
    /* Last resort: scan LMS / AppData / YSR models for the same stem. */
    const peerPath = findPeerGgufByStem(stem);
    if (!peerPath) return primary;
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

export function catalogAsDiscovered(): DiscoveredModel[] {
  scanAndRegisterGgufs();
  const out: DiscoveredModel[] = [];
  for (const m of readCatalog().models) {
    const resolved = resolveCatalogModel(m.id);
    if (!resolved || !fs.existsSync(resolved.path)) continue;
    const refreshed = refreshCatalogModelMeta(resolved);
    out.push({
      id: refreshed.id,
      name: refreshed.name,
      store: "engine" as const,
      baseUrl: engineBaseUrl(),
      virtualId: `engine/${refreshed.id}`,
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

/**
 * Import GGUFs from peer on-disk stores (LM Studio, Magnitude) into the
 * Engine catalog by path — no copy, and the peer app need not be running.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  findCatalogModel,
  upsertCatalogModel,
  type CatalogModel,
} from "./catalog.js";
import { readGgufMeta } from "./gguf.js";

export function lmStudioModelsRoot(): string {
  return (
    process.env.YSR_LMS_MODELS ||
    path.join(os.homedir(), ".lmstudio", "models")
  );
}

/**
 * Magnitude's own model warehouse. Magnitude also reuses LM Studio / HF /
 * llama.cpp caches, so scanning this root plus the LMS root covers the GGUFs
 * it can serve without touching the Magnitude service.
 */
export function magnitudeModelsRoot(): string {
  return (
    process.env.YSR_MAGNITUDE_MODELS ||
    path.join(os.homedir(), ".magnitude", "models")
  );
}

/**
 * True for multimodal projector GGUFs — never catalogued as Engine chat models.
 * Matches `mmproj-….gguf` and LMS-style `…-mmproj-Q8_0.gguf` / `….mmproj.….gguf`.
 */
export function isMmprojGgufName(nameOrPath: string): boolean {
  const base = path.basename(nameOrPath).toLowerCase();
  if (!base.endsWith(".gguf")) return false;
  const stem = base.slice(0, -".gguf".length);
  if (stem.startsWith("mmproj")) return true;
  if (/(?:^|[-_.])mmproj(?:[-_.]|$)/.test(stem)) return true;
  return false;
}

function walkGgufs(dir: string, out: string[], depth: number): void {
  if (depth < 0 || !fs.existsSync(dir)) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    // Hidden entries are app-internal state, never user models — e.g.
    // Magnitude's `.locks/d.removals` deletion quarantine and LMS's
    // `.internal` config. Registering quarantine files put dead "models"
    // in the catalog (2027-01-02). Explicit `models import <path>` still
    // works for any file; this only shapes the automatic disk scan.
    if (e.name.startsWith(".")) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walkGgufs(p, out, depth - 1);
    else if (e.isFile() && e.name.toLowerCase().endsWith(".gguf")) {
      if (isMmprojGgufName(e.name)) continue;
      out.push(p);
    }
  }
}

export function findSiblingMmproj(modelPath: string): string | null {
  const dir = path.dirname(modelPath);
  const base = path.basename(modelPath, ".gguf");
  try {
    const hits: string[] = [];
    for (const name of fs.readdirSync(dir)) {
      if (!name.toLowerCase().endsWith(".gguf")) continue;
      if (!isMmprojGgufName(name)) continue;
      hits.push(path.join(dir, name));
    }
    if (!hits.length) return null;
    const family = (base.split("-")[0] || "").toLowerCase();
    if (family) {
      const preferred = hits.find((p) =>
        path.basename(p).toLowerCase().includes(family),
      );
      if (preferred) return preferred;
    }
    return hits[0] || null;
  } catch {
    /* ignore */
  }
  return null;
}

export function importGgufPath(
  filePath: string,
  opts?: {
    id?: string;
    role?: "target" | "draft";
    /** Suffix when bare id already points at a different path. */
    collisionSuffix?: string;
  },
): CatalogModel {
  const full = path.resolve(filePath);
  if (!fs.existsSync(full)) throw new Error(`File not found: ${full}`);
  if (!full.toLowerCase().endsWith(".gguf")) {
    throw new Error(`Not a GGUF: ${full}`);
  }
  if (isMmprojGgufName(full)) {
    throw new Error(`Refusing to import mmproj as primary model: ${full}`);
  }

  const st = fs.statSync(full);
  let id = (
    opts?.id ||
    path
      .basename(full, ".gguf")
      .replace(/[^a-zA-Z0-9._-]+/g, "-")
      .slice(0, 120)
  )
    .trim()
    .replace(/^local\//i, "")
    .replace(/^engine\//i, "");
  if (!id) {
    id = path
      .basename(full, ".gguf")
      .replace(/[^a-zA-Z0-9._-]+/g, "-")
      .slice(0, 120);
  }
  const existing = findCatalogModel(id);
  if (existing && path.resolve(existing.path) !== full) {
    const suf = (opts?.collisionSuffix || "peer").replace(/[^a-zA-Z0-9._-]/g, "");
    id = `${id}-${suf || "peer"}`;
  }

  let context_length: number | undefined;
  try {
    const meta = readGgufMeta(full);
    context_length = meta.contextLength;
  } catch {
    /* optional */
  }

  const mmproj = findSiblingMmproj(full);
  const row: CatalogModel = {
    id,
    name: id,
    path: full,
    bytes: st.size,
    installed_at: new Date().toISOString(),
    context_length,
    role: opts?.role || "target",
    source_url: `file://${full}`,
    mmproj_path: mmproj || undefined,
    /* Peer path-register — owned copy happens after first successful ExactPath load. */
    owned: false,
  };
  upsertCatalogModel(row);
  return row;
}

export function importLmStudioModels(opts?: {
  filter?: RegExp;
}): CatalogModel[] {
  const root = lmStudioModelsRoot();
  const files: string[] = [];
  walkGgufs(root, files, 6);
  const added: CatalogModel[] = [];
  for (const f of files) {
    if (opts?.filter && !opts.filter.test(f)) continue;
    const row = importGgufPath(f, { collisionSuffix: "lms" });
    added.push(row);
  }
  return added;
}

export function importMagnitudeModels(opts?: {
  filter?: RegExp;
}): CatalogModel[] {
  const root = magnitudeModelsRoot();
  const files: string[] = [];
  walkGgufs(root, files, 6);
  const added: CatalogModel[] = [];
  for (const f of files) {
    if (opts?.filter && !opts.filter.test(f)) continue;
    const row = importGgufPath(f, { collisionSuffix: "magnitude" });
    added.push(row);
  }
  return added;
}

/** Yodia AppData curated GGUFs (factory download) — register by path, no copy. */
export function importAppDataGgufs(opts?: {
  filter?: RegExp;
}): CatalogModel[] {
  const home = os.homedir();
  const roots = [
    path.join(home, ".local", "share", "com.yodiav2.desktop", "models", "gguf"),
  ];
  const envApp = (process.env.YODIA_APP_DATA || "").trim();
  if (envApp) roots.push(path.join(envApp, "models", "gguf"));
  const added: CatalogModel[] = [];
  const seen = new Set<string>();
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    const files: string[] = [];
    walkGgufs(root, files, 4);
    for (const f of files) {
      const key = path.resolve(f);
      if (seen.has(key)) continue;
      seen.add(key);
      if (opts?.filter && !opts.filter.test(f)) continue;
      try {
        added.push(importGgufPath(f, { collisionSuffix: "app" }));
      } catch {
        /* non-fatal */
      }
    }
  }
  return added;
}

/** Common roots that may hold a GGUF after Yodia curated download or LMS. */
export function peerGgufSearchRoots(): string[] {
  const home = os.homedir();
  const roots = [
    lmStudioModelsRoot(),
    magnitudeModelsRoot(),
    path.join(home, ".local", "share", "com.yodiav2.desktop", "models", "gguf"),
    path.join(home, ".yodia-smart-router", "models"),
  ];
  const envApp = (process.env.YODIA_APP_DATA || "").trim();
  if (envApp) roots.push(path.join(envApp, "models", "gguf"));
  return roots;
}

/**
 * Find a live GGUF whose basename stem matches (e.g. Bonsai-27B-Q1_0),
 * even when the catalog path was wiped by a factory reset.
 */
export function findPeerGgufByStem(stem: string): string | null {
  const want = stem
    .trim()
    .replace(/\.gguf$/i, "")
    .replace(/-lms$/i, "")
    .replace(/-ollama$/i, "");
  if (!want) return null;
  const wantLower = want.toLowerCase();
  for (const root of peerGgufSearchRoots()) {
    if (!fs.existsSync(root)) continue;
    const files: string[] = [];
    walkGgufs(root, files, 6);
    for (const f of files) {
      const base = path.basename(f, ".gguf");
      if (base.toLowerCase() === wantLower) return f;
    }
  }
  return null;
}

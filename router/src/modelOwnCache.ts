/**
 * Copy peer-registered GGUFs into YSR's owned models dir after a successful
 * ExactPath load — but only when the peer file has lived on disk long enough
 * (default 7 days). One-off LMS tests stay peer-path-only until they age in.
 * Never touches peer files. Disk-short → leave peer path in place.
 */
import fs from "node:fs";
import path from "node:path";
import {
  type CatalogModel,
  isOwnedModelPath,
  upsertCatalogModel,
} from "./catalog.js";
import { ensureYsrDirs, modelsDir, ysrHome } from "./paths.js";

const HEADROOM_BYTES = 64 * 1024 * 1024;
const DAY_MS = 24 * 60 * 60 * 1000;
const DEFAULT_MIN_AGE_DAYS = 7;

/** Min peer-file age (days) before adopt copy. `0` = copy on first success (legacy). */
export function adoptPeerMinAgeDays(): number {
  const raw = Number(process.env.YSR_ADOPT_PEER_MIN_AGE_DAYS);
  if (Number.isFinite(raw) && raw >= 0) return raw;
  return DEFAULT_MIN_AGE_DAYS;
}

/**
 * Best-effort "how long has this peer file been on disk": earliest of
 * birthtime (when the FS provides a real one) and mtime. Using the earliest
 * keeps long-lived LMS weights aged-in even if mtime was touched; brand-new
 * downloads stay young. Epoch/zero birthtimes are ignored (common on Linux).
 */
export function peerFileAgeMs(filePath: string, nowMs = Date.now()): number | null {
  try {
    const st = fs.statSync(filePath);
    const candidates: number[] = [];
    const birth = Number(st.birthtimeMs);
    const mtime = Number(st.mtimeMs);
    /* Ignore unset birthtime (0 / epoch) — many Linux FS report that. */
    if (Number.isFinite(birth) && birth > 24 * 60 * 60 * 1000) {
      candidates.push(birth);
    }
    if (Number.isFinite(mtime) && mtime > 0) candidates.push(mtime);
    if (!candidates.length) return null;
    const created = Math.min(...candidates);
    return Math.max(0, nowMs - created);
  } catch {
    return null;
  }
}

export function peerFileOldEnoughToAdopt(
  filePath: string,
  opts?: { nowMs?: number; minAgeDays?: number },
): boolean {
  const days =
    opts?.minAgeDays != null ? opts.minAgeDays : adoptPeerMinAgeDays();
  if (days <= 0) return true;
  const age = peerFileAgeMs(filePath, opts?.nowMs);
  if (age == null) return false;
  return age >= days * DAY_MS;
}

function logOwn(msg: string): void {
  try {
    ensureYsrDirs();
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `own-cache: ${msg}\n`,
    );
  } catch {
    /* ignore */
  }
}

/** Free bytes on the volume that holds `dir`, or null if unknown. */
export function diskFreeBytes(dir: string): number | null {
  try {
    ensureYsrDirs();
    const target = fs.existsSync(dir) ? dir : path.dirname(dir);
    const s = fs.statfsSync(target);
    return Number(s.bavail) * Number(s.bsize);
  } catch {
    return null;
  }
}

function copyFileAtomic(src: string, dest: string): void {
  const partial = `${dest}.partial`;
  try {
    if (fs.existsSync(partial)) fs.unlinkSync(partial);
  } catch {
    /* ignore */
  }
  fs.copyFileSync(src, partial);
  fs.renameSync(partial, dest);
}

function ownedDestFor(
  srcPath: string,
  bytes: number,
  preferredBase?: string,
): string {
  const base =
    preferredBase ||
    path.basename(srcPath).replace(/[^a-zA-Z0-9._-]+/g, "-");
  const dest = path.join(modelsDir(), base);
  if (!fs.existsSync(dest)) return dest;
  try {
    const st = fs.statSync(dest);
    if (st.size === bytes) return dest;
  } catch {
    /* fall through */
  }
  const stem = base.replace(/\.gguf$/i, "");
  return path.join(modelsDir(), `${stem}-owned.gguf`);
}

/**
 * After ExactPath has successfully loaded peer weights, copy GGUF (+ mmproj)
 * into `~/.yodia-smart-router/models` when the peer file is ≥7 days old on disk
 * (override `YSR_ADOPT_PEER_MIN_AGE_DAYS`) and free space allows.
 * Fresh peer downloads stay path-registered so one-off LMS tests can be removed
 * without leaving a YSR-owned duplicate. Short disk / I/O / too-young → keep peer path.
 */
export function adoptPeerModelIntoOwnedCache(row: CatalogModel): CatalogModel {
  if (process.env.YSR_ADOPT_PEER_COPY === "0") return row;
  if (!row.path || !fs.existsSync(row.path)) return row;
  if (isOwnedModelPath(row.path)) {
    if (!row.owned) {
      const marked = { ...row, owned: true as const };
      upsertCatalogModel(marked);
      return marked;
    }
    return row;
  }

  if (!peerFileOldEnoughToAdopt(row.path)) {
    const age = peerFileAgeMs(row.path);
    const needDays = adoptPeerMinAgeDays();
    const ageDays =
      age != null ? (age / DAY_MS).toFixed(1) : "?";
    logOwn(
      `skip copy ${row.id}: peer file age ${ageDays}d < ${needDays}d — keep peer path`,
    );
    return row;
  }

  let bytes = row.bytes || 0;
  try {
    bytes = fs.statSync(row.path).size;
  } catch {
    return row;
  }

  let mmprojSrc = (row.mmproj_path || "").trim();
  let mmprojBytes = 0;
  if (mmprojSrc && fs.existsSync(mmprojSrc)) {
    try {
      mmprojBytes = fs.statSync(mmprojSrc).size;
    } catch {
      mmprojSrc = "";
      mmprojBytes = 0;
    }
  } else {
    mmprojSrc = "";
  }

  const need = bytes + mmprojBytes + HEADROOM_BYTES;
  const free = diskFreeBytes(modelsDir());
  if (free != null && free < need) {
    logOwn(
      `skip copy ${row.id}: need ~${Math.ceil(need / (1024 * 1024))}MiB, ` +
        `free ~${Math.ceil(free / (1024 * 1024))}MiB — keep peer path`,
    );
    return row;
  }

  ensureYsrDirs();
  const dest = ownedDestFor(row.path, bytes);
  try {
    if (
      !fs.existsSync(dest) ||
      fs.statSync(dest).size !== bytes
    ) {
      logOwn(`copy ${row.path} → ${dest}`);
      copyFileAtomic(row.path, dest);
    }
  } catch (err) {
    logOwn(
      `copy failed for ${row.id}: ${err instanceof Error ? err.message : String(err)}`,
    );
    try {
      if (fs.existsSync(`${dest}.partial`)) fs.unlinkSync(`${dest}.partial`);
    } catch {
      /* ignore */
    }
    return row;
  }

  let mmprojDest: string | undefined;
  if (mmprojSrc) {
    mmprojDest = ownedDestFor(
      mmprojSrc,
      mmprojBytes,
      path.basename(mmprojSrc).replace(/[^a-zA-Z0-9._-]+/g, "-"),
    );
    try {
      if (
        !fs.existsSync(mmprojDest) ||
        fs.statSync(mmprojDest).size !== mmprojBytes
      ) {
        copyFileAtomic(mmprojSrc, mmprojDest);
      }
    } catch (err) {
      logOwn(
        `mmproj copy failed for ${row.id}: ${
          err instanceof Error ? err.message : String(err)
        } — keeping GGUF owned, peer mmproj`,
      );
      mmprojDest = row.mmproj_path;
    }
  }

  const next: CatalogModel = {
    ...row,
    path: dest,
    bytes,
    owned: true,
    peer_source_path: row.peer_source_path || row.path,
    source_url: `file://${dest}`,
    mmproj_path: mmprojDest || row.mmproj_path,
  };
  upsertCatalogModel(next);
  logOwn(`adopted ${row.id} → owned cache`);
  return next;
}

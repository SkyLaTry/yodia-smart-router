/**
 * First online auto-route in a serve session needs HITL; after Accept, later
 * auto online picks skip confirmation until serve exit (or explicit clear).
 * Optional short disk TTL so a quick restart still asks once.
 */
import fs from "node:fs";
import path from "node:path";
import { ensureYsrDirs, ysrHome } from "./paths.js";

const DEFAULT_TTL_MS = 12 * 60 * 60 * 1000; /* 12h */

type TrustFile = {
  trusted: boolean;
  accepted_at?: string;
  expires_at?: string;
};

/** In-memory for current serve process (source of truth while up). */
let memoryTrusted: boolean | null = null;

function trustPath(): string {
  return path.join(ysrHome(), "hitl", "online_trust.json");
}

function ttlMs(): number {
  const raw = Number(process.env.YSR_ONLINE_TRUST_TTL_MS);
  if (Number.isFinite(raw) && raw >= 0) return raw;
  return DEFAULT_TTL_MS;
}

function readDisk(): TrustFile | null {
  try {
    const p = trustPath();
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, "utf8")) as TrustFile;
  } catch {
    return null;
  }
}

function writeDisk(row: TrustFile): void {
  try {
    ensureYsrDirs();
    fs.mkdirSync(path.join(ysrHome(), "hitl"), { recursive: true });
    fs.writeFileSync(trustPath(), JSON.stringify(row, null, 2) + "\n");
  } catch {
    /* best-effort */
  }
}

export function isOnlineSessionTrusted(): boolean {
  if (memoryTrusted === true) return true;
  if (memoryTrusted === false) return false;
  const disk = readDisk();
  if (!disk?.trusted) return false;
  if (disk.expires_at) {
    const exp = Date.parse(disk.expires_at);
    if (Number.isFinite(exp) && Date.now() > exp) {
      clearOnlineSessionTrust();
      return false;
    }
  }
  memoryTrusted = true;
  return true;
}

export function markOnlineSessionTrusted(): void {
  memoryTrusted = true;
  const now = Date.now();
  const ttl = ttlMs();
  writeDisk({
    trusted: true,
    accepted_at: new Date(now).toISOString(),
    expires_at:
      ttl > 0 ? new Date(now + ttl).toISOString() : undefined,
  });
}

export function clearOnlineSessionTrust(): void {
  memoryTrusted = false;
  try {
    const p = trustPath();
    if (fs.existsSync(p)) fs.unlinkSync(p);
  } catch {
    /* ignore */
  }
}

/** @internal tests */
export function resetOnlineSessionTrustForTests(): void {
  memoryTrusted = null;
  clearOnlineSessionTrust();
  memoryTrusted = null;
}

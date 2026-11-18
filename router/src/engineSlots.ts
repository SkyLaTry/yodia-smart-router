/**
 * ExactPath session KV — proxy llama-server slot save/restore over UDS/TCP.
 *
 * ExactPath listens on a UNIX socket by default, so Yodia must not dial
 * :18766 directly. These helpers run inside the router process.
 */
import fs from "node:fs";
import path from "node:path";
import { engineHttpRequest } from "./engineHttp.js";
import { ysrHome } from "./paths.js";

export type SlotOpResult = {
  ok: boolean;
  slot_id: number;
  filename: string;
  message?: string;
};

/** Soft ceiling — prune only when total `.bin` size exceeds this (default 8 GiB). */
export const SLOT_DISK_TRIGGER_BYTES = 8 * 1024 * 1024 * 1024;
/**
 * After a trigger, delete oldest bins until total is ≤ this (default 7 GiB).
 * Leaves ~1 GiB headroom so the next save does not immediately re-trigger.
 */
export const SLOT_DISK_TARGET_BYTES = 7 * 1024 * 1024 * 1024;

export function slotsDir(home = ysrHome()): string {
  return path.join(home, "slots");
}

function envGiBBytes(name: string, fallback: number): number {
  const raw = Number(process.env[name] || 0);
  if (!Number.isFinite(raw) || raw <= 0) return fallback;
  return Math.floor(raw * 1024 * 1024 * 1024);
}

/** Trigger / target bytes (env: `YSR_SLOT_DISK_BUDGET_GB` / `YSR_SLOT_DISK_TARGET_GB`). */
export function slotDiskBudgetBytes(): {
  trigger: number;
  target: number;
} {
  const trigger = envGiBBytes("YSR_SLOT_DISK_BUDGET_GB", SLOT_DISK_TRIGGER_BYTES);
  let target = envGiBBytes("YSR_SLOT_DISK_TARGET_GB", SLOT_DISK_TARGET_BYTES);
  // Never target above trigger — keep at least 1 GiB headroom when both are set.
  if (target >= trigger) {
    target = Math.max(1, trigger - 1024 * 1024 * 1024);
  }
  return { trigger, target };
}

/**
 * If `$YSR_HOME/slots` exceeds the trigger budget, delete oldest `.bin` files
 * until total ≤ target (default 8 GiB → ≤7 GiB). No-op under the trigger.
 */
export function pruneSlotDiskBudget(
  dir = slotsDir(),
  budgets = slotDiskBudgetBytes(),
): { removed: number; bytesFreed: number; totalAfter: number } {
  const { trigger, target } = budgets;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return { removed: 0, bytesFreed: 0, totalAfter: 0 };
  }

  const files: { path: string; size: number; mtimeMs: number }[] = [];
  let total = 0;
  for (const ent of entries) {
    if (!ent.isFile() || !ent.name.endsWith(".bin")) continue;
    const fp = path.join(dir, ent.name);
    try {
      const st = fs.statSync(fp);
      total += st.size;
      files.push({ path: fp, size: st.size, mtimeMs: st.mtimeMs });
    } catch {
      /* skip unreadable */
    }
  }

  if (total <= trigger) {
    return { removed: 0, bytesFreed: 0, totalAfter: total };
  }

  files.sort((a, b) => a.mtimeMs - b.mtimeMs);
  let removed = 0;
  let bytesFreed = 0;
  for (const file of files) {
    if (total <= target) break;
    try {
      fs.unlinkSync(file.path);
      total -= file.size;
      bytesFreed += file.size;
      removed += 1;
    } catch {
      /* keep going */
    }
  }
  return { removed, bytesFreed, totalAfter: total };
}

function sanitizeToken(raw: string, max: number): string {
  let out = "";
  for (const ch of raw) {
    if (out.length >= max) break;
    if (/[a-zA-Z0-9_-]/.test(ch)) out += ch;
    else if (ch === "." || ch === ":") out += "_";
  }
  return out || "session";
}

export function slotFilename(sessionId: string, fingerprint: string): string {
  const sid = sanitizeToken(sessionId, 64);
  const fp = sanitizeToken(fingerprint, 24);
  return fp ? `${sid}__${fp}.bin` : `${sid}.bin`;
}

async function pickIdleSlotId(): Promise<number> {
  const res = await engineHttpRequest("/slots", {
    method: "GET",
    timeoutMs: 5_000,
  });
  if (!res.ok) return 0;
  try {
    const slots = JSON.parse(res.body.toString("utf8")) as Array<{
      id?: number;
      is_processing?: boolean;
    }>;
    if (!Array.isArray(slots)) return 0;
    let fallback = 0;
    for (const slot of slots) {
      const id = Number(slot.id ?? 0);
      if (fallback === 0) fallback = id;
      if (!slot.is_processing) return id;
    }
    return fallback;
  } catch {
    return 0;
  }
}

async function postSlotAction(
  action: "save" | "restore",
  filename: string,
): Promise<{ ok: boolean; slot_id: number; message?: string }> {
  const slotId = await pickIdleSlotId();
  const body = JSON.stringify({ filename });
  const res = await engineHttpRequest(`/slots/${slotId}?action=${action}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body,
    timeoutMs: 120_000,
  });
  if (!res.ok) {
    return {
      ok: false,
      slot_id: slotId,
      message: `slot ${action} HTTP ${res.status}: ${res.body
        .toString("utf8")
        .slice(0, 200)}`,
    };
  }
  return { ok: true, slot_id: slotId };
}

/** Restore disk KV into ExactPath before a turn (no-op when file missing). */
export async function restoreSessionSlot(
  sessionId: string,
  fingerprint: string,
): Promise<SlotOpResult> {
  const filename = slotFilename(sessionId, fingerprint);
  const filePath = path.join(ysrHome(), "slots", filename);
  if (!fs.existsSync(filePath)) {
    return {
      ok: false,
      slot_id: 0,
      filename,
      message: "no cached slot file",
    };
  }
  const r = await postSlotAction("restore", filename);
  return { ...r, filename };
}

/** Persist ExactPath KV after a turn. */
export async function saveSessionSlot(
  sessionId: string,
  fingerprint: string,
): Promise<SlotOpResult> {
  const filename = slotFilename(sessionId, fingerprint);
  const dir = slotsDir();
  fs.mkdirSync(dir, { recursive: true });
  const r = await postSlotAction("save", filename);
  if (r.ok) {
    try {
      pruneSlotDiskBudget(dir);
    } catch {
      /* prune is best-effort — never fail the save */
    }
  }
  return { ...r, filename };
}

/** Prefill boost flag written by Yodia after Breeze frees VRAM. */
export function readPrefillBoostActive(): boolean {
  try {
    const fp = path.join(ysrHome(), "prefill_boost.json");
    if (!fs.existsSync(fp)) return false;
    const raw = JSON.parse(fs.readFileSync(fp, "utf8")) as {
      active?: boolean;
    };
    return Boolean(raw.active);
  } catch {
    return false;
  }
}

export function writePrefillBoostActive(active: boolean): void {
  const fp = path.join(ysrHome(), "prefill_boost.json");
  fs.mkdirSync(path.dirname(fp), { recursive: true });
  fs.writeFileSync(
    fp,
    JSON.stringify({ active, ubatch_floor: 1024 }, null, 2),
    "utf8",
  );
}

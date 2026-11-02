import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import type { OnlineProvider, QualityMode } from "./types.js";

export type HitlRequest = {
  id: string;
  reason: string;
  provider_id: string;
  model: string;
  created_at: string;
};

export type HitlReply = {
  ok: boolean;
  accepted?: boolean;
  error?: string;
  provider?: OnlineProvider;
};

export function defaultHitlDir(): string {
  return (
    process.env.YSR_HITL_DIR ||
    path.join(os.homedir(), ".yodia-smart-router", "hitl")
  );
}

function ensureDir(dir: string): void {
  fs.mkdirSync(dir, { recursive: true });
}

export function writeOnlineConfirmRequest(
  hitlDir: string,
  reason: string,
  providerId: string,
  model: string,
): HitlRequest {
  ensureDir(path.join(hitlDir, "pending"));
  const id = `online_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const req: HitlRequest = {
    id,
    reason,
    provider_id: providerId,
    model,
    created_at: new Date().toISOString(),
  };
  fs.writeFileSync(
    path.join(hitlDir, "pending", `${id}.json`),
    JSON.stringify(req, null, 2),
  );
  return req;
}

export async function waitHitlReply(
  hitlDir: string,
  id: string,
  timeoutMs = 120_000,
): Promise<HitlReply> {
  const replyPath = path.join(hitlDir, "reply", `${id}.json`);
  const pendingPath = path.join(hitlDir, "pending", `${id}.json`);
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (fs.existsSync(replyPath)) {
      try {
        const raw = fs.readFileSync(replyPath, "utf8");
        fs.unlinkSync(replyPath);
        try {
          fs.unlinkSync(pendingPath);
        } catch {
          /* ignore */
        }
        return JSON.parse(raw) as HitlReply;
      } catch (err) {
        return {
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        };
      }
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  try {
    fs.unlinkSync(pendingPath);
  } catch {
    /* ignore */
  }
  return { ok: false, accepted: false, error: "confirmation timed out" };
}

export function completeHitlReply(hitlDir: string, id: string, reply: HitlReply): void {
  ensureDir(path.join(hitlDir, "reply"));
  fs.writeFileSync(
    path.join(hitlDir, "reply", `${id}.json`),
    JSON.stringify(reply, null, 2),
  );
}

export function listPendingHitl(hitlDir: string): HitlRequest[] {
  const dir = path.join(hitlDir, "pending");
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => f.endsWith(".json"))
    .map((f) => {
      try {
        return JSON.parse(
          fs.readFileSync(path.join(dir, f), "utf8"),
        ) as HitlRequest;
      } catch {
        return null;
      }
    })
    .filter((x): x is HitlRequest => Boolean(x));
}

export function parseQualityMode(raw: string | undefined): QualityMode {
  if (raw === "calibrated" || raw === "turbo_research") return raw;
  return "verified";
}

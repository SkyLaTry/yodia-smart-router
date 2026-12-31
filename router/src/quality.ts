import fs from "node:fs";
import path from "node:path";
import { ysrHome, ensureYsrDirs } from "./paths.js";

export type QualityEvent = {
  at: string;
  kind: "exact_forward" | "estimate_accept" | "estimate_reject" | "online_ok" | "online_deny" | "error" | "paging";
  detail?: string;
  residual?: number;
};

export type QualityStats = {
  mode: string;
  exact_path_forwards: number;
  estimate_accepts: number;
  estimate_rejects: number;
  online_routes_accepted: number;
  online_routes_denied: number;
  last_error?: string;
  updated_at: string;
  history?: QualityEvent[];
  paging?: {
    prefetch_calls: number;
    fitless_loads: number;
    last_tier?: string;
  };
};

const HISTORY_MAX = 50;

function statsPath(): string {
  return path.join(ysrHome(), "quality.json");
}

export function readQualityStats(): QualityStats {
  ensureYsrDirs();
  try {
    const s = JSON.parse(fs.readFileSync(statsPath(), "utf8")) as QualityStats;
    if (!Array.isArray(s.history)) s.history = [];
    if (!s.paging) {
      s.paging = { prefetch_calls: 0, fitless_loads: 0 };
    }
    return s;
  } catch {
    return {
      mode: process.env.YSR_QUALITY_MODE || "verified",
      exact_path_forwards: 0,
      estimate_accepts: 0,
      estimate_rejects: 0,
      online_routes_accepted: 0,
      online_routes_denied: 0,
      updated_at: new Date().toISOString(),
      history: [],
      paging: { prefetch_calls: 0, fitless_loads: 0 },
    };
  }
}

function pushHistory(s: QualityStats, ev: QualityEvent): void {
  const hist = s.history || [];
  hist.push(ev);
  while (hist.length > HISTORY_MAX) hist.shift();
  s.history = hist;
}

function writeQualityStats(s: QualityStats): void {
  ensureYsrDirs();
  s.updated_at = new Date().toISOString();
  fs.writeFileSync(statsPath(), JSON.stringify(s, null, 2) + "\n");
}

export function recordExactForward(): void {
  const s = readQualityStats();
  s.exact_path_forwards += 1;
  s.estimate_rejects += 1;
  pushHistory(s, {
    at: new Date().toISOString(),
    kind: "exact_forward",
    detail: "chat_completion_exact_path",
  });
  pushHistory(s, {
    at: new Date().toISOString(),
    kind: "estimate_reject",
    detail: "bootstrap_or_chat_layer_exact",
  });
  writeQualityStats(s);
}

export function recordEstimateResult(accepted: boolean, residual?: number): void {
  const s = readQualityStats();
  if (accepted) s.estimate_accepts += 1;
  else s.estimate_rejects += 1;
  pushHistory(s, {
    at: new Date().toISOString(),
    kind: accepted ? "estimate_accept" : "estimate_reject",
    residual,
  });
  writeQualityStats(s);
}

export function recordOnline(accepted: boolean): void {
  const s = readQualityStats();
  if (accepted) s.online_routes_accepted += 1;
  else s.online_routes_denied += 1;
  pushHistory(s, {
    at: new Date().toISOString(),
    kind: accepted ? "online_ok" : "online_deny",
  });
  writeQualityStats(s);
}

export function recordError(msg: string): void {
  const s = readQualityStats();
  s.last_error = msg.slice(0, 500);
  pushHistory(s, {
    at: new Date().toISOString(),
    kind: "error",
    detail: msg.slice(0, 200),
  });
  writeQualityStats(s);
}

export function recordFitlessLoad(tier: string): void {
  const s = readQualityStats();
  if (!s.paging) s.paging = { prefetch_calls: 0, fitless_loads: 0 };
  s.paging.fitless_loads += 1;
  s.paging.last_tier = tier;
  pushHistory(s, {
    at: new Date().toISOString(),
    kind: "paging",
    detail: `fitless_load tier=${tier}`,
  });
  writeQualityStats(s);
}

export function recordPrefetch(): void {
  const s = readQualityStats();
  if (!s.paging) s.paging = { prefetch_calls: 0, fitless_loads: 0 };
  s.paging.prefetch_calls += 1;
  writeQualityStats(s);
}

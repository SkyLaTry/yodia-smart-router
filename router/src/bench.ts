/**
 * Live Engine bench — tok/s + EstimatePath profile → published JSON table.
 */
import fs from "node:fs";
import path from "node:path";
import { ensureEngineModel, getEngineStatus } from "./engineRuntime.js";
import { profileModelEstimatePath, readEngineProfile } from "./engineProfile.js";
import { findCatalogModel, readCatalog } from "./catalog.js";
import { ysrHome, ensureYsrDirs, engineBaseUrl } from "./paths.js";
import { localAwareFetch } from "./localFetch.js";
import type { QualityMode } from "./types.js";

export type BenchRow = {
  modelId: string;
  prompt_tokens_est: number;
  completion_tokens: number;
  latency_ms: number;
  tok_per_s: number;
  estimate_accept_rate: number | null;
  fitless: boolean | null;
  speculative: boolean | null;
  ok: boolean;
  error?: string;
  at: string;
};

async function chatOnce(
  model: string,
  prompt: string,
  maxTokens: number,
): Promise<{ text: string; ms: number }> {
  const t0 = Date.now();
  const res = await localAwareFetch(`${engineBaseUrl()}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: prompt }],
      max_tokens: maxTokens,
      temperature: 0,
      stream: false,
    }),
  });
  const ms = Date.now() - t0;
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`engine chat ${res.status}: ${body.slice(0, 200)}`);
  }
  const json = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
    usage?: { completion_tokens?: number };
  };
  const text = json.choices?.[0]?.message?.content || "";
  return { text, ms };
}

function estimateTokens(s: string): number {
  return Math.max(1, Math.ceil(s.length / 4));
}

export async function runLiveBench(opts?: {
  modelId?: string;
  qualityMode?: QualityMode;
  maxTokens?: number;
}): Promise<{ rows: BenchRow[]; tablePath: string }> {
  ensureYsrDirs();
  const cat = readCatalog();
  const modelId =
    opts?.modelId ||
    cat.models.find((m) => m.role !== "draft")?.id ||
    cat.models[0]?.id;
  if (!modelId) {
    throw new Error("No catalog model — run models pull-smoke first");
  }
  const row = findCatalogModel(modelId);
  if (!row) throw new Error(`Unknown model ${modelId}`);

  const qualityMode = opts?.qualityMode || "verified";
  let profile = readEngineProfile(modelId);
  if (!profile) {
    profile = profileModelEstimatePath(modelId, row.path, qualityMode);
  }

  const st = await ensureEngineModel(modelId, {
    contextSize: 2048,
    qualityMode,
  });
  if (!st.running) {
    throw new Error(st.error || "engine failed to start");
  }

  const prompt =
    "Reply with exactly: OK. Then list three prime numbers under 20.";
  const maxTokens = opts?.maxTokens ?? 64;
  const rows: BenchRow[] = [];

  try {
    /* warmup */
    await chatOnce(st.modelId || modelId, "Say hi in one word.", 8);
    const { text, ms } = await chatOnce(
      st.modelId || modelId,
      prompt,
      maxTokens,
    );
    const completion_tokens = estimateTokens(text);
    const tok_per_s = completion_tokens / Math.max(ms / 1000, 0.001);
    rows.push({
      modelId,
      prompt_tokens_est: estimateTokens(prompt),
      completion_tokens,
      latency_ms: ms,
      tok_per_s: Math.round(tok_per_s * 100) / 100,
      estimate_accept_rate: profile.acceptRate,
      fitless: st.fitless ?? null,
      speculative: st.speculative ?? null,
      ok: true,
      at: new Date().toISOString(),
    });
  } catch (err) {
    rows.push({
      modelId,
      prompt_tokens_est: 0,
      completion_tokens: 0,
      latency_ms: 0,
      tok_per_s: 0,
      estimate_accept_rate: profile.acceptRate,
      fitless: getEngineStatus().fitless ?? null,
      speculative: null,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      at: new Date().toISOString(),
    });
  }

  const dir = path.join(ysrHome(), "benches");
  fs.mkdirSync(dir, { recursive: true });
  const tablePath = path.join(dir, "latest.json");
  const histPath = path.join(dir, "history.jsonl");
  const table = {
    engine: "yodia-engine",
    qualityMode,
    note: "tok/s via ExactPath llama-server; accept_rate from dim-shaped EstimatePath profile",
    rows,
    engine_status: getEngineStatus(),
    profile_summary: {
      acceptRate: profile.acceptRate,
      meanRelResidual: profile.meanRelResidual,
      layers: profile.layers.length,
      architecture: profile.architecture,
    },
  };
  fs.writeFileSync(tablePath, JSON.stringify(table, null, 2) + "\n");
  fs.appendFileSync(histPath, JSON.stringify(table) + "\n");
  return { rows, tablePath };
}

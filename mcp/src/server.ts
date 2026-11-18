#!/usr/bin/env node
/**
 * Minimal stdio JSON-RPC MCP server for yodia-smart-router.
 */
import readline from "node:readline";
import { readCatalog } from "../../router/src/catalog.js";
import { discoverLocalModels } from "../../router/src/discover.js";
import {
  adoptEngineIfRunning,
  getEngineStatus,
} from "../../router/src/engineRuntime.js";
import {
  loadEngineModel,
  unloadEngine,
} from "../../router/src/engineLifecycle.js";
import { syncHarness, type HarnessKind } from "../../router/src/harnessSync.js";
import { localAwareFetch } from "../../router/src/localFetch.js";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  completeHitlReply,
  defaultHitlDir,
  listPendingHitl,
} from "../../router/src/presets.js";
import { pullModel } from "../../router/src/pull.js";
import { readQualityStats, recordEstimateResult } from "../../router/src/quality.js";
import { resolveLlamaServerBinary } from "../../router/src/paths.js";
import { calibrateSketchDim } from "../../router/src/math/calibrate.js";
import { pipelineMatmul, type Tensor } from "../../router/src/math/sketch.js";
import { parseQualityMode } from "../../router/src/presets.js";

const SERVER_NAME = "yodia-smart-router";
const SERVER_VERSION = "0.1.0";

type JsonRpc = {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
};

function send(msg: unknown): void {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

function result(id: string | number | null | undefined, payload: unknown): void {
  send({ jsonrpc: "2.0", id: id ?? null, result: payload });
}

function error(
  id: string | number | null | undefined,
  code: number,
  message: string,
): void {
  send({ jsonrpc: "2.0", id: id ?? null, error: { code, message } });
}

function toolText(text: string): {
  content: Array<{ type: string; text: string }>;
} {
  return { content: [{ type: "text", text }] };
}

const TOOLS = [
  {
    name: "router_status",
    description: "Router + Engine + quality counters + HITL pending.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "list_local_models",
    description:
      "Engine catalog + optional LMS/Ollama/llama.cpp/TurboQuant if running.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "models_pull",
    description:
      "Download a GGUF into ~/.yodia-smart-router/models (no LMS/Ollama).",
    inputSchema: {
      type: "object",
      properties: {
        url: { type: "string" },
        id: { type: "string" },
      },
      required: ["url"],
    },
  },
  {
    name: "engine_start",
    description: "Load a catalog model into Yodia Engine ExactPath (llama-server).",
    inputSchema: {
      type: "object",
      properties: { model_id: { type: "string" } },
      required: ["model_id"],
    },
  },
  {
    name: "engine_stop",
    description:
      "Unload Yodia Engine (free VRAM/RAM). Same as idle TTL unload.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "engine_load",
    description: "On-demand load a catalog model into ExactPath (exclusive swap).",
    inputSchema: {
      type: "object",
      properties: {
        model_id: { type: "string" },
        context_size: { type: "number" },
      },
      required: ["model_id"],
    },
  },
  {
    name: "sync_harness_models",
    description:
      "Refresh harness provider model list from Engine catalog (evo/pi/prime/…).",
    inputSchema: {
      type: "object",
      properties: {
        harness: {
          type: "string",
          description: "evo | pi | prime | hermes | openclaw | opencode | claude",
        },
      },
    },
  },
  {
    name: "confirm_online_route",
    description: "Accept or deny a pending online API route (HITL).",
    inputSchema: {
      type: "object",
      properties: {
        request_id: { type: "string" },
        accept: { type: "boolean" },
      },
      required: ["accept"],
    },
  },
  {
    name: "research_matmul",
    description:
      "Run adaptive CountSketch Estimate→Verify→Exact on random tensors; records quality.",
    inputSchema: {
      type: "object",
      properties: {
        rows: { type: "number" },
        cols: { type: "number" },
        rel_budget: { type: "number" },
      },
    },
  },
];

async function tryServeControl(
  endpoint: "/v1/ysr/engine/load" | "/v1/ysr/engine/unload",
  payload: Record<string, unknown>,
  timeoutMs: number,
): Promise<Record<string, unknown> | null> {
  const port = Number(process.env.YSR_PORT || 18765);
  try {
    const res = await localAwareFetch(`http://127.0.0.1:${port}${endpoint}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs,
    });
    const text = await res.text();
    const parsed = JSON.parse(text || "{}") as Record<string, unknown>;
    if (res.ok || parsed.engine || parsed.error) return parsed;
    return null;
  } catch {
    return null;
  }
}

async function callTool(
  name: string,
  args: Record<string, unknown>,
): Promise<ReturnType<typeof toolText>> {
  const hitlDir = process.env.YSR_HITL_DIR || defaultHitlDir();
  if (name === "router_status") {
    await adoptEngineIfRunning();
    return toolText(
      JSON.stringify(
        {
          service: SERVER_NAME,
          version: SERVER_VERSION,
          port: Number(process.env.YSR_PORT || 18765),
          quality_mode: process.env.YSR_QUALITY_MODE || "verified",
          online_enabled: process.env.YSR_ONLINE_ENABLED === "1",
          hitl_dir: hitlDir,
          pending_online: listPendingHitl(hitlDir),
          engine: getEngineStatus(),
          quality: readQualityStats(),
          llama_server: resolveLlamaServerBinary(),
          catalog_count: readCatalog().models.length,
        },
        null,
        2,
      ),
    );
  }
  if (name === "list_local_models") {
    const models = await discoverLocalModels();
    return toolText(JSON.stringify({ models }, null, 2));
  }
  if (name === "models_pull") {
    const url = String(args.url || "").trim();
    if (!url) return toolText(JSON.stringify({ ok: false, error: "url required" }));
    const id = args.id ? String(args.id) : undefined;
    const row = await pullModel({ url, id });
    return toolText(JSON.stringify({ ok: true, model: row }, null, 2));
  }
  if (name === "engine_start" || name === "engine_load") {
    const modelId = String(args.model_id || "").trim();
    if (!modelId) {
      return toolText(JSON.stringify({ ok: false, error: "model_id required" }));
    }
    const ctxRaw = Number(args.context_size ?? 0);
    const contextSize =
      Number.isFinite(ctxRaw) && ctxRaw > 0 ? Math.floor(ctxRaw) : undefined;
    const viaServe = await tryServeControl(
      "/v1/ysr/engine/load",
      {
        model_id: modelId,
        ...(contextSize ? { context_size: contextSize } : {}),
      },
      300_000,
    );
    if (viaServe) {
      return toolText(JSON.stringify(viaServe, null, 2));
    }
    const st = await loadEngineModel(
      modelId,
      contextSize ? { contextSize } : undefined,
    );
    return toolText(JSON.stringify({ ok: st.running, engine: st }, null, 2));
  }
  if (name === "engine_stop") {
    const viaServe = await tryServeControl("/v1/ysr/engine/unload", {}, 60_000);
    if (viaServe) {
      return toolText(JSON.stringify(viaServe));
    }
    const st = await unloadEngine("manual");
    return toolText(JSON.stringify({ ok: true, engine: st }));
  }
  if (name === "sync_harness_models") {
    const harness = String(args.harness || "evo") as HarnessKind;
    const routerRoot = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      "../../..",
    );
    const result = syncHarness({
      harness,
      routerRoot,
      port: Number(process.env.YSR_PORT || 18765),
    });
    return toolText(
      JSON.stringify(
        {
          ok: true,
          harness: result.harness,
          home: result.home,
          models: result.manifest.models.map((m) => m.id),
          written: result.written,
        },
        null,
        2,
      ),
    );
  }
  if (name === "confirm_online_route") {
    const accept = Boolean(args.accept);
    let requestId = String(args.request_id || "").trim();
    const pending = listPendingHitl(hitlDir);
    if (!requestId) requestId = pending[0]?.id || "";
    if (!requestId) {
      return toolText(
        JSON.stringify({ ok: false, error: "No pending online route request" }),
      );
    }
    completeHitlReply(hitlDir, requestId, {
      ok: true,
      accepted: accept,
      error: accept ? undefined : "user declined",
    });
    return toolText(
      JSON.stringify({ ok: true, request_id: requestId, accepted: accept }),
    );
  }
  if (name === "research_matmul") {
    const rows = Math.min(64, Math.max(2, Number(args.rows) || 16));
    const cols = Math.min(128, Math.max(2, Number(args.cols) || 64));
    let s = 7;
    const Wd = new Float32Array(rows * cols);
    const xd = new Float32Array(cols);
    for (let i = 0; i < Wd.length; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      Wd[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
    }
    for (let i = 0; i < xd.length; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      xd[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
    }
    const W: Tensor = { rows, cols, data: Wd };
    const x: Tensor = { rows: cols, cols: 1, data: xd };
    const mode = parseQualityMode(process.env.YSR_QUALITY_MODE);
    const cal = calibrateSketchDim(W, x, {
      qualityMode: mode,
      relBudget: args.rel_budget != null ? Number(args.rel_budget) : undefined,
    });
    const pipe = pipelineMatmul(W, x, {
      sketchDim: cal.sketchDim,
      relBudget: args.rel_budget != null ? Number(args.rel_budget) : 0.12,
    });
    recordEstimateResult(pipe.accepted, pipe.residual);
    return toolText(JSON.stringify({ ok: true, calibrate: cal, pipeline: pipe }, null, 2));
  }
  return toolText(JSON.stringify({ error: `Unknown tool: ${name}` }));
}

async function handle(msg: JsonRpc): Promise<void> {
  const method = msg.method || "";
  if (method === "initialize") {
    result(msg.id, {
      protocolVersion: "2024-11-05",
      capabilities: { tools: {} },
      serverInfo: { name: SERVER_NAME, version: SERVER_VERSION },
    });
    return;
  }
  if (method === "notifications/initialized" || method === "initialized") return;
  if (method === "tools/list") {
    result(msg.id, { tools: TOOLS });
    return;
  }
  if (method === "tools/call") {
    const params = msg.params || {};
    const name = String(params.name || "");
    const args = (params.arguments || {}) as Record<string, unknown>;
    try {
      result(msg.id, await callTool(name, args));
    } catch (err) {
      error(msg.id, -32000, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  if (method === "ping") {
    result(msg.id, {});
    return;
  }
  if (msg.id !== undefined && msg.id !== null) {
    error(msg.id, -32601, `Method not found: ${method}`);
  }
}

async function main(): Promise<void> {
  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      await handle(JSON.parse(trimmed) as JsonRpc);
    } catch (err) {
      error(null, -32700, err instanceof Error ? err.message : String(err));
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

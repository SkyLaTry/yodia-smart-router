/**
 * Console Engine self-test — start, warm, load largest non-draft (or explicit target), chat,
 * report tok/s + ctx + GPU/RAM offload + peer health.
 *
 *   npm run test:engine
 *   node dist/router/src/cli.js engine test [model-id]
 *   npx tsx router/src/cli.ts engine test [model-id]
 */
import fs from "node:fs";
import path from "node:path";
import { execSync } from "node:child_process";
import { findCatalogModel, readCatalog, scanAndRegisterGgufs } from "./catalog.js";
import { importLmStudioModels } from "./lmsImport.js";
import {
  adoptEngineIfRunning,
  ensureEngineModel,
  getEngineStatus,
  stopEngine,
} from "./engineRuntime.js";
import { probeHardware } from "./hardware.js";
import {
  describeResolvedLlamaBinary,
  engineBaseUrl,
  ensureYsrDirs,
  rankLlamaBinaries,
  readHookStats,
  resolveLlamaServerBinary,
  ysrHome,
} from "./paths.js";
import { probePeerHealth } from "./discover.js";
import { localAwareFetch } from "./localFetch.js";
import { readGgufMeta } from "./gguf.js";
import { decodeRoofline, kvBytesPerToken, modelGeometry } from "./roofline.js";
import { resolveDraftModel } from "./draft.js";
import { planLoad } from "./loadPlanner.js";
import { specMetricsFromTimings } from "./specMetrics.js";
import { writeSpecFeedback } from "./specFeedback.js";

export type EngineSelfTestReport = {
  ok: boolean;
  at: string;
  checks: Array<{ name: string; ok: boolean; detail?: string }>;
  metrics: Record<string, unknown>;
  chat?: {
    prompt: string;
    reply: string;
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    latency_ms: number;
    tok_per_s_completion: number;
    tok_per_s_reported?: number | null;
    timings?: Record<string, unknown>;
  };
  errors: string[];
};

function check(
  checks: EngineSelfTestReport["checks"],
  name: string,
  ok: boolean,
  detail?: string,
): void {
  checks.push({ name, ok, detail });
}

function bytesGiB(n: number): string {
  return `${(n / 1024 ** 3).toFixed(2)} GiB`;
}

function nvidiaSnapshot(): {
  name?: string;
  vramTotalMiB?: number;
  vramUsedMiB?: number;
  util?: number;
} | null {
  try {
    const out = execSync(
      "nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits",
      { encoding: "utf8", timeout: 5000 },
    ).trim();
    const parts = (out.split("\n")[0] || "").split(",").map((s) => s.trim());
    return {
      name: parts[0],
      vramTotalMiB: Number(parts[1]) || undefined,
      vramUsedMiB: Number(parts[2]) || undefined,
      util: Number(parts[3]) || undefined,
    };
  } catch {
    return null;
  }
}

function pickTestModel(explicit?: string): string {
  scanAndRegisterGgufs();
  try {
    importLmStudioModels();
  } catch {
    /* ignore */
  }
  if (explicit) return explicit;
  const env = (process.env.YSR_TEST_MODEL || "").trim();
  if (env) return env;
  const cat = readCatalog();
  const targets = cat.models
    .filter((m) => m.role !== "draft")
    .sort((a, b) => (b.bytes || 0) - (a.bytes || 0));
  if (targets[0]) return targets[0].id;
  throw new Error(
    "No catalog model. Run: models import-lms  or  models pull-smoke",
  );
}

async function completionSpeed(
  nPredict = 256,
): Promise<{
  ms: number;
  timings?: Record<string, unknown>;
  tok_s: number;
}> {
  const t0 = Date.now();
  const chatTimeoutMs =
    Number(process.env.YSR_CHAT_TIMEOUT_MS || 0) || 300_000;
  const res = await localAwareFetch(`${engineBaseUrl()}/completion`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      prompt:
        "Explain in detail how GPU memory bandwidth limits transformer inference.",
      n_predict: nPredict,
      temperature: 0,
      cache_prompt: false,
      ignore_eos: true,
    }),
    signal: AbortSignal.timeout(chatTimeoutMs),
    timeoutMs: chatTimeoutMs,
  });
  const ms = Date.now() - t0;
  const body = (await res.json()) as {
    error?: { message?: string };
    timings?: Record<string, unknown>;
  };
  if (!res.ok) {
    throw new Error(
      `completion ${res.status}: ${body.error?.message || "fail"}`,
    );
  }
  const tps =
    typeof body.timings?.predicted_per_second === "number"
      ? (body.timings.predicted_per_second as number)
      : 0;
  return { ms, timings: body.timings, tok_s: tps };
}

async function chatCompletion(
  model: string,
  prompt: string,
  maxTokens: number,
): Promise<{
  text: string;
  ms: number;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  };
  timings?: Record<string, unknown>;
}> {
  const t0 = Date.now();
  const chatTimeoutMs =
    Number(process.env.YSR_CHAT_TIMEOUT_MS || 0) ||
    (process.env.YSR_COMPUTE_MODE === "cpu" || process.env.YSR_YE_CPU_ONLY === "1"
      ? 900_000
      : 300_000);
  const res = await localAwareFetch(`${engineBaseUrl()}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: prompt }],
      max_tokens: maxTokens,
      temperature: 0,
      stream: false,
      /* Reasoning models: keep visible reply short for the smoke check */
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: AbortSignal.timeout(chatTimeoutMs),
    timeoutMs: chatTimeoutMs,
  });
  const ms = Date.now() - t0;
  const body = (await res.json()) as {
    error?: { message?: string };
    choices?: Array<{
      message?: {
        content?: string;
        reasoning_content?: string;
      };
    }>;
    usage?: {
      prompt_tokens?: number;
      completion_tokens?: number;
      total_tokens?: number;
    };
    timings?: Record<string, unknown>;
  };
  if (!res.ok) {
    throw new Error(
      `chat ${res.status}: ${body.error?.message || JSON.stringify(body).slice(0, 200)}`,
    );
  }
  const msg = body.choices?.[0]?.message;
  const text =
    (msg?.content || "").trim() ||
    (msg?.reasoning_content || "").trim() ||
    "";
  return {
    text,
    ms,
    usage: body.usage,
    timings: body.timings,
  };
}

export async function runEngineSelfTest(opts?: {
  modelId?: string;
  keepRunning?: boolean;
  maxTokens?: number;
  contextSize?: number;
}): Promise<EngineSelfTestReport> {
  ensureYsrDirs();
  const checks: EngineSelfTestReport["checks"] = [];
  const errors: string[] = [];
  const at = new Date().toISOString();

  let modelId: string;
  try {
    modelId = pickTestModel(opts?.modelId);
    check(checks, "catalog_model", true, modelId);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    check(checks, "catalog_model", false, msg);
    return {
      ok: false,
      at,
      checks,
      metrics: {},
      errors: [msg],
    };
  }

  const row = findCatalogModel(modelId);
  check(checks, "model_file_exists", Boolean(row && fs.existsSync(row.path)), row?.path);
  if (!row || !fs.existsSync(row.path)) {
    errors.push("model GGUF missing");
  }

  const hw = probeHardware();
  check(
    checks,
    "hardware_probe",
    true,
    `${hw.backend} gpu=${hw.gpuName || "none"} vram=${bytesGiB(hw.vramBytes)} (${hw.vramSource}) ram_avail=${bytesGiB(hw.ramBytes)}`,
  );

  const peers = await probePeerHealth();
  for (const p of peers) {
    /* Peers are optional — Engine is standalone. Report, don't fail. */
    check(
      checks,
      `peer_${p.store}`,
      true,
      p.reachable
        ? `reachable ${p.modelCount} models @ ${p.baseUrl}${p.note ? ` — ${p.note}` : ""}`
        : `not running${p.note ? ` — ${p.note}` : ""}`,
    );
  }

  const ranked = rankLlamaBinaries({ preferGpu: !hw.cpuOnly });
  const binary = resolveLlamaServerBinary();
  const binInfo = describeResolvedLlamaBinary();
  check(
    checks,
    "llama_server_binary",
    Boolean(binary),
    binary
      ? `${binary} accel=${binInfo?.accel} ye=${binInfo?.yeHook}`
      : "MISSING",
  );
  if (binary && !hw.cpuOnly && binInfo?.accel === "cpu") {
    check(
      checks,
      "gpu_binary_preferred",
      false,
      "GPU present but resolved binary is CPU-only — set YSR_LLAMA_SERVER to LMS cuda/vulkan",
    );
  } else if (binary && !hw.cpuOnly) {
    check(
      checks,
      "gpu_binary_preferred",
      binInfo?.accel === "cuda" || binInfo?.accel === "vulkan",
      `accel=${binInfo?.accel}`,
    );
  }

  let ggufMeta: ReturnType<typeof readGgufMeta> | null = null;
  if (row) {
    try {
      ggufMeta = readGgufMeta(row.path);
      check(
        checks,
        "gguf_meta",
        true,
        `ctx=${ggufMeta.contextLength} layers=${ggufMeta.blockCount} arch=${ggufMeta.architecture}`,
      );
    } catch (err) {
      check(
        checks,
        "gguf_meta",
        false,
        err instanceof Error ? err.message : String(err),
      );
    }
  }

  const weightBytes = row ? fs.statSync(row.path).size : 0;
  const nLayers = ggufMeta?.blockCount || 32;
  const plan = planLoad({
    weightBytes,
    modelMaxCtx: ggufCtxOr(ggufMeta?.contextLength, 0),
    jobFloorCtx: opts?.contextSize && opts.contextSize > 0
      ? opts.contextSize
      : ggufCtxOr(ggufMeta?.contextLength, 262144),
    nLayers,
    hw,
    qualityMode: "verified",
    bestContext: true,
    bytesPerToken: ggufMeta
      ? kvBytesPerToken(modelGeometry(ggufMeta), process.env.YSR_CTK || "q8_0")
      : undefined,
  });
  const draft = resolveDraftModel(row || null);

  const gpuBefore = nvidiaSnapshot();

  await adoptEngineIfRunning();
  /* Force clean load for metric clarity */
  await stopEngine();

  let st;
  try {
    st = await ensureEngineModel(modelId, {
      /* omit contextSize → Engine uses Yodia-best (model max ∩ VRAM) */
      qualityMode: "verified",
      ...(opts?.contextSize && opts.contextSize > 0
        ? { contextSize: opts.contextSize }
        : {}),
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    errors.push(msg);
    check(checks, "engine_start", false, msg);
    return { ok: false, at, checks, metrics: { plan, draft }, errors };
  }

  check(checks, "engine_running", Boolean(st.running), st.error || `pid=${st.pid}`);
  check(checks, "engine_warmed", Boolean(st.warmed), st.warmed ? "first-token warmup ok" : "warmup skipped/failed");
  const ctxFloorOk = (st.contextSize || 0) >= 65536;
  check(
    checks,
    "context_size",
    ctxFloorOk,
    `${st.contextSize} (Yodia locked ≥65k; mode=${plan.computeMode} pack=${plan.packSource}; model max ${ggufMeta?.contextLength || "?"})`,
  );
  check(
    checks,
    "gpu_offload",
    hw.cpuOnly ||
      plan.computeMode === "cpu" ||
      (st.nGpuLayers || 0) > 0,
    `ngl=${st.nGpuLayers} / layers=${st.nLayers ?? nLayers} backend=${hw.backend} mode=${plan.computeMode}`,
  );

  const hierarchyPath = path.join(ysrHome(), "hierarchy.json");
  let hierarchy: unknown = null;
  if (fs.existsSync(hierarchyPath)) {
    try {
      hierarchy = JSON.parse(fs.readFileSync(hierarchyPath, "utf8")).latest;
      check(checks, "hierarchy_telemetry", true, JSON.stringify(hierarchy));
    } catch {
      check(checks, "hierarchy_telemetry", false, "parse error");
    }
  } else {
    check(checks, "hierarchy_telemetry", false, "missing hierarchy.json");
  }

  const prompt =
    process.env.YSR_TEST_PROMPT ||
    "Reply with exactly: ENGINE OK";
  const maxTokens = opts?.maxTokens ?? 32;
  let chat: EngineSelfTestReport["chat"] | undefined;
  let specMetrics: ReturnType<typeof specMetricsFromTimings> = null;

  try {
    const r = await chatCompletion(st.modelId || modelId, prompt, maxTokens);
    const looksOk =
      r.text.length > 0 ||
      (r.usage?.completion_tokens || 0) > 0 ||
      /engine\s*ok|ok/i.test(r.text);
    check(
      checks,
      "chat_completion",
      looksOk,
      r.text.slice(0, 120) || `(empty content, completion_tokens=${r.usage?.completion_tokens || 0})`,
    );

    /* Sustained decode — /completion + ignore_eos; chat under-reports on
     * reasoning models and short max_tokens samples. */
    await completionSpeed(32);
    let bestTok = 0;
    let bestTimings: Record<string, unknown> | undefined;
    let bestMs = 0;
    for (let i = 0; i < 3; i++) {
      const speed = await completionSpeed(256);
      if (speed.tok_s > bestTok) {
        bestTok = speed.tok_s;
        bestTimings = speed.timings;
        bestMs = speed.ms;
      }
    }
    const tok_s = bestTok;
    chat = {
      prompt,
      reply: r.text.slice(0, 500),
      prompt_tokens: r.usage?.prompt_tokens,
      completion_tokens: r.usage?.completion_tokens,
      total_tokens: r.usage?.total_tokens,
      latency_ms: bestMs,
      tok_per_s_completion: Math.round(tok_s * 1000) / 1000,
      tok_per_s_reported: tok_s > 0 ? tok_s : null,
      timings: bestTimings || r.timings,
    };
    check(
      checks,
      "tok_per_s",
      tok_s > 0.5,
      `${tok_s.toFixed(2)} tok/s (completion) latency=${bestMs}ms`,
    );

    const specM = specMetricsFromTimings(bestTimings);
    specMetrics = specM;
    /* Close the adaptive-width loop with the one timing source we have:
     * persist acceptance so the next launch can grow or shrink the width. */
    if (specM) {
      const width = Number(process.env.YSR_NGRAM_WIDTH) || 6;
      writeSpecFeedback(specM.acceptRatio, width);
    }
    if (specM) {
      check(
        checks,
        "speculative_accept",
        specM.effective || specM.draftTokens < 32,
        `accept=${(specM.acceptRatio * 100).toFixed(0)}% ` +
          `(${specM.acceptedTokens}/${specM.draftTokens} draft) ` +
          `~${specM.acceptedPerStep.toFixed(2)} tok/step`,
      );
    }

    /*
     * Report throughput against the machine's bandwidth ceiling. A low fraction
     * means kernel efficiency, not memory, is the limit — which is the only way
     * to tell whether a config change can still help.
     */
    if (ggufMeta) {
      try {
        const geom = modelGeometry(ggufMeta);
        const rl = decodeRoofline({
          geom,
          gpuFraction: nLayers > 0 ? Math.min(1, (st.nGpuLayers || 0) / nLayers) : 1,
          kvPositions: Math.min(st.contextSize || 0, chat.prompt_tokens || 0),
          cacheType: process.env.YSR_CTK || "q8_0",
          measuredTokensPerSecond: tok_s,
        });
        const pct = (rl.achievedFraction || 0) * 100;
        check(
          checks,
          "roofline",
          true,
          `${tok_s.toFixed(1)}/${rl.maxTokensPerSecond.toFixed(0)} tok/s = ${pct.toFixed(0)}% of ` +
            `bandwidth ceiling; bottleneck=${rl.bottleneck}; ` +
            `active=${(rl.activeWeightBytes / 1024 ** 3).toFixed(2)} GiB/token`,
        );
      } catch {
        /* roofline is diagnostic only */
      }
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    errors.push(msg);
    check(checks, "chat_completion", false, msg);
  }

  const gpuAfter = nvidiaSnapshot();
  const hook = readHookStats();

  const metrics: Record<string, unknown> = {
    modelId,
    modelPath: row?.path,
    weight_bytes: weightBytes,
    weight_gib: Number((weightBytes / 1024 ** 3).toFixed(3)),
    gguf: ggufMeta
      ? {
          architecture: ggufMeta.architecture,
          contextLength: ggufMeta.contextLength,
          blockCount: ggufMeta.blockCount,
        }
      : null,
    plan: {
      contextSize: plan.contextSize,
      nGpuLayers: plan.nGpuLayers,
      flashAttn: plan.flashAttn,
      speculative: plan.speculative,
      fitless: plan.fitless,
      gpuRatio: plan.gpuRatio,
      hybrid: plan.hybrid,
      computeMode: plan.computeMode,
      packSource: plan.packSource,
      layersRam: plan.layersRam,
    },
    engine: getEngineStatus(),
    binary_rank_top5: ranked.slice(0, 5).map((b) => ({
      path: b.path,
      accel: b.accel,
      ye: b.yeHook,
      score: Math.round(b.score),
    })),
    draft: {
      path: draft.path,
      id: draft.id,
      source: draft.source,
    },
    hierarchy,
    hook_stats: hook,
    speculative_metrics: specMetrics,
    peers,
    nvidia_before: gpuBefore,
    nvidia_after: gpuAfter,
    vram_delta_mib:
      gpuBefore?.vramUsedMiB != null && gpuAfter?.vramUsedMiB != null
        ? gpuAfter.vramUsedMiB - gpuBefore.vramUsedMiB
        : null,
    offload: {
      layers_total: st.nLayers ?? nLayers,
      layers_gpu: Math.min(st.nGpuLayers ?? 0, st.nLayers ?? nLayers),
      layers_gpu_flag: st.nGpuLayers ?? 0,
      layers_cpu_ram: Math.max(
        0,
        (st.nLayers ?? nLayers) -
          Math.min(st.nGpuLayers ?? 0, st.nLayers ?? nLayers),
      ),
      context_size: st.contextSize,
      speculative: st.speculative,
      draft: st.draftModel,
      flash_attn: st.flashAttn,
      fitless: st.fitless,
      warmed: st.warmed,
      binary_accel: st.binaryAccel,
      compute_mode: plan.computeMode,
      hybrid: plan.hybrid,
      pack_source: plan.packSource,
    },
  };

  const ok = checks.every((c) => c.ok) && errors.length === 0;

  const outDir = path.join(ysrHome(), "benches");
  fs.mkdirSync(outDir, { recursive: true });
  const report: EngineSelfTestReport = {
    ok,
    at,
    checks,
    metrics,
    chat,
    errors,
  };
  const outPath = path.join(outDir, "engine-self-test.json");
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n");
  fs.appendFileSync(
    path.join(outDir, "engine-self-test.history.jsonl"),
    JSON.stringify(report) + "\n",
  );

  if (!opts?.keepRunning) {
    /* leave running by default for interactive follow-up? user may want keep.
     * Default: keep running so they can chat; unload with engine stop. */
  }
  if (process.env.YSR_TEST_UNLOAD === "1") {
    await stopEngine();
  }

  return report;
}

function ggufCtxOr(n: number | undefined, fallback: number): number {
  return n && n > 0 ? n : fallback;
}

/** Pretty console print for CLI. */
export function printEngineSelfTest(report: EngineSelfTestReport): void {
  console.log("\n=== Yodia Engine self-test ===\n");
  for (const c of report.checks) {
    console.log(`${c.ok ? "PASS" : "FAIL"}  ${c.name}${c.detail ? ` — ${c.detail}` : ""}`);
  }
  console.log("\n--- metrics ---");
  const m = report.metrics;
  const off = m.offload as Record<string, unknown> | undefined;
  const eng = m.engine as Record<string, unknown> | undefined;
  console.log(
    JSON.stringify(
      {
        ok: report.ok,
        model: m.modelId,
        weight_gib: m.weight_gib,
        context_size: off?.context_size,
        layers_gpu: off?.layers_gpu,
        layers_cpu_ram: off?.layers_cpu_ram,
        layers_total: off?.layers_total,
        speculative: off?.speculative,
        draft: off?.draft,
        fitless: off?.fitless,
        warmed: off?.warmed,
        binary: eng?.binary,
        binary_accel: off?.binary_accel,
        vram_delta_mib: m.vram_delta_mib,
        nvidia_after: m.nvidia_after,
        chat: report.chat
          ? {
              reply: report.chat.reply,
              latency_ms: report.chat.latency_ms,
              tok_per_s: report.chat.tok_per_s_completion,
              prompt_tokens: report.chat.prompt_tokens,
              completion_tokens: report.chat.completion_tokens,
            }
          : null,
        saved: path.join(ysrHome(), "benches", "engine-self-test.json"),
      },
      null,
      2,
    ),
  );
  if (!report.ok) {
    console.log("\nErrors:", report.errors);
  }
  console.log("");
}

import http from "node:http";
import {
  findCatalogModel,
  readCatalog,
  resolveCatalogModel,
} from "./catalog.js";
import {
  discoverCatalogModels,
  discoverLocalModels,
  isExplicitCatalogRequest,
  resolveUpstream,
  scanPeerModelStores,
} from "./discover.js";
import {
  resolveCatalogGlm47StyleTools,
  resolveCatalogReasoning,
} from "./providerManifest.js";
import {
  adoptEngineIfRunning,
  getEngineHealthSnapshot,
  getEngineStatus,
} from "./engineRuntime.js";
import {
  beginEngineRequest,
  endEngineRequest,
  getIdleUnloadSec,
  idleMsRemaining,
  loadEngineModel,
  startIdleUnloadWatcher,
  syncEngineActivityBaseline,
  unloadEngine,
} from "./engineLifecycle.js";
import {
  forwardChatCompletions,
  forwardOnline,
  pipeUpstreamResponse,
} from "./forward.js";
import {
  defaultHitlDir,
  parseQualityMode,
  waitHitlReply,
  writeOnlineConfirmRequest,
} from "./presets.js";
import {
  loadYsrRouterEnv,
  resolveLlamaServerBinary,
  modelsDir,
  ysrHome,
  readHookStats,
} from "./paths.js";
import {
  readQualityStats,
  recordExactForward,
  recordError,
  recordEstimateResult,
  recordOnline,
} from "./quality.js";
import { calibrateSketchDim, plantedLowRank } from "./math/calibrate.js";
import { pipelineAttention } from "./math/attention.js";
import { pipelineMatmul, type Tensor } from "./math/sketch.js";
import { listEngineProfiles, readEngineProfile } from "./engineProfile.js";
import { pipelineGeometricAttention } from "./math/geometricAttention.js";
import { DRAFT_PROFILES, resolveDraftModel } from "./draft.js";
import { buildProviderManifest } from "./providerManifest.js";
import { pickAutoRoute, pickBest, scoreCandidates } from "./score.js";
import {
  classifyAutoIntent,
  requestHasVisionParts,
  requestWantsTools,
} from "./autoIntent.js";
import {
  clearOnlineSessionTrust,
  isOnlineSessionTrusted,
  markOnlineSessionTrusted,
} from "./onlineSessionTrust.js";
import type { DiscoveredModel, OnlineProvider, RouterConfig } from "./types.js";
import fs from "node:fs";
import path from "node:path";

function logAutoRoute(msg: string): void {
  try {
    fs.appendFileSync(
      path.join(ysrHome(), "logs", "engine.log"),
      `auto-route: ${msg}\n`,
    );
  } catch {
    /* ignore */
  }
}


function randFill(data: Float32Array, seed: number): void {
  let s = seed >>> 0;
  for (let i = 0; i < data.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    data[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
  }
}

/** Status sample on planted low-rank W (EstimatePath can accept under verified). */
function sketchDemoSample(qualityMode: RouterConfig["qualityMode"]): {
  accepted: boolean;
  residual: number;
  relResidual: number;
  sketchDim: number;
  kind: string;
  note: string;
} {
  const W = plantedLowRank(8, 32, 4, 99);
  const dataX = new Float32Array(32);
  randFill(dataX, 101);
  const x: Tensor = { rows: 32, cols: 1, data: dataX };
  const cal = calibrateSketchDim(W, x, {
    qualityMode,
    kinds: ["factorized", "sketch", "lowrank"],
    kMax: 8,
  });
  return {
    accepted: cal.accepted,
    residual: cal.residual,
    relResidual: cal.relResidual,
    sketchDim: cal.sketchDim,
    kind: cal.kind,
    note: "planted rank-4 W; factorized EstimatePath (no counter bump)",
  };
}

function readHierarchyLatest(): unknown {
  try {
    const p = path.join(ysrHome(), "hierarchy.json");
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return null;
  }
}

function readJsonBody(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      try {
        const raw = Buffer.concat(chunks).toString("utf8") || "{}";
        resolve(JSON.parse(raw) as Record<string, unknown>);
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function promptChars(body: Record<string, unknown>): number {
  const messages = body.messages;
  if (!Array.isArray(messages)) return 0;
  let n = 0;
  for (const m of messages) {
    if (!m || typeof m !== "object") continue;
    const c = (m as { content?: unknown }).content;
    if (typeof c === "string") n += c.length;
    else if (Array.isArray(c)) n += JSON.stringify(c).length;
  }
  return n;
}

function requestHasVision(body: Record<string, unknown>): boolean {
  return requestHasVisionParts(body);
}

async function forwardOnlineWithSessionTrust(
  config: RouterConfig,
  body: Record<string, unknown>,
  res: http.ServerResponse,
  routeHeaders: Record<string, string>,
): Promise<boolean> {
  const provider = onlineFromEnv();
  if (!provider) {
    res.writeHead(503, { "content-type": "application/json" });
    res.end(
      JSON.stringify({
        error: {
          message:
            "Online provider not configured (YSR_ONLINE_BASE_URL / API_KEY / MODEL).",
        },
      }),
    );
    return false;
  }

  if (!isOnlineSessionTrusted()) {
    const hitl = writeOnlineConfirmRequest(
      config.hitlDir,
      "Route this completion to an online API provider (ysr/auto)",
      provider.id,
      provider.model,
    );
    const reply = await waitHitlReply(config.hitlDir, hitl.id);
    if (!reply.ok || !reply.accepted) {
      recordOnline(false);
      clearOnlineSessionTrust();
      return false;
    }
    markOnlineSessionTrusted();
  }

  recordOnline(true);
  const useProvider = provider;
  const onlineRes = await forwardOnline({ provider: useProvider, body });
  await pipeUpstreamResponse(
    onlineRes,
    res,
    {
      ...routeHeaders,
      "x-ysr-route": `online/${useProvider.model}`,
    },
    { passthroughUpstreamHeaders: true },
  );
  return true;
}

function isNamespacedModelId(requested: string): boolean {
  const t = requested.trim();
  return /^(engine|local)\//i.test(t);
}

function onlineFromEnv(): OnlineProvider | null {
  const baseUrl = (process.env.YSR_ONLINE_BASE_URL || "").trim();
  const apiKey = (process.env.YSR_ONLINE_API_KEY || "").trim();
  const model = (process.env.YSR_ONLINE_MODEL || "").trim();
  if (!baseUrl || !apiKey || !model) return null;
  return {
    id: process.env.YSR_ONLINE_PROVIDER_ID || "online",
    baseUrl,
    apiKey,
    model,
  };
}

export function createRouterServer(config: RouterConfig): http.Server {
  loadYsrRouterEnv();
  void adoptEngineIfRunning().then(() => syncEngineActivityBaseline());
  startIdleUnloadWatcher();

  return http.createServer(async (req, res) => {
    const url = new URL(req.url || "/", `http://${config.host}:${config.port}`);
    try {
      if (req.method === "GET" && (url.pathname === "/health" || url.pathname === "/v1/health")) {
        // Lean + sync — never await adopt/load and never probe nvidia-smi here.
        // Yodia polls /health while chat holds the engine lock; full getEngineStatus()
        // used to call probeHardware() (execSync nvidia-smi) on every probe and
        // wedged the event loop under a storm → Recv-Q backlog + Waiting for model.
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            ok: true,
            service: "yodia-smart-router",
            engine: getEngineHealthSnapshot(),
          }),
        );
        return;
      }

      if (req.method === "GET" && url.pathname === "/v1/ysr/status") {
        await adoptEngineIfRunning();
        const sketch = sketchDemoSample(config.qualityMode);
        const draft = resolveDraftModel(readCatalog().models[0] || null);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            home: ysrHome(),
            models_dir: modelsDir(),
            quality: readQualityStats(),
            engine: {
              ...getEngineStatus(),
              idle_unload_sec: getIdleUnloadSec(),
              idle_ms_remaining: idleMsRemaining(),
            },
            hierarchy: readHierarchyLatest(),
            profiles: listEngineProfiles().map((p) => ({
              modelId: p.modelId,
              acceptRate: p.acceptRate,
              meanRelResidual: p.meanRelResidual,
              architecture: p.architecture,
              layers: p.layers.length,
            })),
            draft_profiles: DRAFT_PROFILES,
            draft_resolved: draft,
            provider: buildProviderManifest({ port: config.port }),
            catalog: readCatalog().models.map((m) => ({
              id: m.id,
              bytes: m.bytes,
              path: m.path,
              role: m.role || "target",
            })),
            llama_server: resolveLlamaServerBinary(),
            estimate_path_kernel: {
              hooked: Boolean(
                resolveLlamaServerBinary()?.includes("ye-llama") ||
                  resolveLlamaServerBinary()?.endsWith("/ye-llama-server"),
              ),
              hook_stats: readHookStats(),
              env: {
                GGML_YE_ESTIMATE: process.env.GGML_YE_ESTIMATE || "0",
                YSR_YE_ENABLE: process.env.YSR_YE_ENABLE || "0",
                YSR_YE_CPU_LAYERS: process.env.YSR_YE_CPU_LAYERS || "0",
                YSR_QUALITY_MODE: process.env.YSR_QUALITY_MODE || "verified",
              },
            },
            estimate_path_demo: sketch,
            thesis: {
              quality_law: "verified equivalence via Estimate→Verify→Exact",
              estimate_path:
                "in-kernel ggml_mul_mat CountSketch cache + VerifyGate",
              attention_estimate: "linear_attention + speculative -md",
              exact_path: "ye-llama-server (llama.cpp) / fallback llama-server",
              speculative:
                "Auto -md when speculative && draft (env / role=draft / auto_smallest)",
            },
          }),
        );
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/ysr/research/matmul") {
        const body = await readJsonBody(req);
        const rows = Math.min(128, Math.max(2, Number(body.rows) || 16));
        const cols = Math.min(256, Math.max(2, Number(body.cols) || 64));
        const seed = Number(body.seed) || 7;
        const plantedRank =
          body.planted_rank != null ? Number(body.planted_rank) : 0;
        const W =
          plantedRank > 0
            ? plantedLowRank(rows, cols, plantedRank, seed)
            : (() => {
                const Wd = new Float32Array(rows * cols);
                randFill(Wd, seed);
                return { rows, cols, data: Wd } as Tensor;
              })();
        const xd = new Float32Array(cols);
        randFill(xd, seed + 1);
        const x: Tensor = { rows: cols, cols: 1, data: xd };
        const cal = calibrateSketchDim(W, x, {
          qualityMode: config.qualityMode,
          relBudget:
            body.rel_budget != null ? Number(body.rel_budget) : undefined,
        });
        const pipe = pipelineMatmul(W, x, {
          sketchDim: cal.sketchDim,
          kind: cal.kind,
          relBudget:
            body.rel_budget != null
              ? Number(body.rel_budget)
              : config.qualityMode === "turbo_research"
                ? 0.35
                : config.qualityMode === "calibrated"
                  ? 0.2
                  : 0.12,
        });
        recordEstimateResult(pipe.accepted, pipe.residual);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            calibrate: cal,
            pipeline: pipe,
            planted_rank: plantedRank || null,
          }),
        );
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/ysr/research/attention") {
        const body = await readJsonBody(req);
        const n = Math.min(32, Math.max(2, Number(body.seq) || 4));
        const d = Math.min(64, Math.max(2, Number(body.dim) || 8));
        const seed = Number(body.seed) || 3;
        const mode = String(body.mode || "geometric");
        const Qd = new Float32Array(n * d);
        const Kd = new Float32Array(n * d);
        const Vd = new Float32Array(n * d);
        randFill(Qd, seed);
        randFill(Kd, seed + 1);
        randFill(Vd, seed + 2);
        const Q: Tensor = { rows: n, cols: d, data: Qd };
        const K: Tensor = { rows: n, cols: d, data: Kd };
        const V: Tensor = { rows: n, cols: d, data: Vd };
        const pipe =
          mode === "linear"
            ? pipelineAttention(Q, K, V, {
                relBudget:
                  body.rel_budget != null ? Number(body.rel_budget) : 0.5,
              })
            : pipelineGeometricAttention(Q, K, V, {
                relBudget:
                  body.rel_budget != null ? Number(body.rel_budget) : 0.35,
                bits: body.bits != null ? Number(body.bits) : 8,
              });
        recordEstimateResult(pipe.accepted, pipe.residual);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ mode, pipeline: pipe }));
        return;
      }

      if (req.method === "GET" && url.pathname === "/v1/ysr/profile") {
        const id = url.searchParams.get("model") || "";
        const p = id
          ? readEngineProfile(id)
          : listEngineProfiles()[0] || null;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ profile: p, all: listEngineProfiles() }));
        return;
      }

      if (req.method === "GET" && url.pathname === "/v1/models") {
        // Engine catalog (+ throttled peer-disk GGUF import). Live LMS/Ollama
        // HTTP probes stay opt-in — they used to add 1–5s under boot storms.
        const manifest = buildProviderManifest({ port: config.port });
        const wantPeers =
          url.searchParams.get("peers") === "1" ||
          process.env.YSR_MODELS_INCLUDE_PEERS === "1";
        const live = await discoverLocalModels({ catalogOnly: !wantPeers });
        const extras = live
          .filter((m) => m.store !== "engine")
          .map((m) => ({
            id: m.virtualId,
            object: "model" as const,
            owned_by: m.store,
          }));
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            object: "list",
            data: [
              ...manifest.models.map((m) => ({
                id: m.id,
                object: "model",
                owned_by: "yodia-smart-router",
                name: m.name,
                ...(m.contextLength
                  ? { context_length: m.contextLength }
                  : {}),
              })),
              ...extras,
            ],
          }),
        );
        return;
      }

      if (req.method === "GET" && url.pathname === "/v1/ysr/provider") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify(buildProviderManifest({ port: config.port }), null, 2),
        );
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/ysr/engine/load") {
        const body = await readJsonBody(req);
        let modelId = String(body.model_id || body.model || "").trim();
        if (!modelId) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: "model_id required" } }));
          return;
        }
        if (modelId === "auto" || modelId === "ysr/auto") {
          const pick = pickAutoRoute(discoverCatalogModels(), {
            promptChars: 0,
            wantsTools: false,
            wantsVision: false,
            qualityMode: config.qualityMode,
            jobFloorCtx: config.jobFloorCtx,
            intent: "general",
            preferLocal: true,
            onlineAllowed: false,
          });
          const picked =
            pick?.kind === "local"
              ? pick.candidate.model
              : resolveUpstream(discoverCatalogModels(), modelId);
          if (!picked) {
            res.writeHead(404, { "content-type": "application/json" });
            res.end(
              JSON.stringify({
                error: {
                  message:
                    "No catalog model available to resolve ysr/auto (pull or import a GGUF first)",
                },
              }),
            );
            return;
          }
          modelId = picked.id;
        }
        const ctxRaw = Number(body.context_size ?? body.contextSize ?? 0);
        const contextSize =
          Number.isFinite(ctxRaw) && ctxRaw > 0 ? Math.floor(ctxRaw) : undefined;
        const st = await loadEngineModel(modelId, {
          qualityMode: config.qualityMode,
          ...(contextSize ? { contextSize } : {}),
        });
        res.writeHead(st.running ? 200 : 503, {
          "content-type": "application/json",
        });
        res.end(
          JSON.stringify({
            ok: st.running,
            engine: st,
            idle_ms_remaining: idleMsRemaining(),
          }),
        );
        return;
      }

      if (
        req.method === "POST" &&
        (url.pathname === "/v1/ysr/engine/unload" ||
          url.pathname === "/v1/ysr/engine/stop")
      ) {
        const st = await unloadEngine("manual");
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ ok: true, engine: st }));
        return;
      }

      // Session KV — Yodia posts here; router reaches ExactPath over UDS.
      if (
        req.method === "POST" &&
        (url.pathname === "/v1/ysr/slots/restore" ||
          url.pathname === "/v1/ysr/slots/save")
      ) {
        const body = await readJsonBody(req);
        const sessionId = String(body.session_id || body.sessionId || "").trim();
        const fingerprint = String(
          body.fingerprint || body.launch_fingerprint || "",
        ).trim();
        if (!sessionId) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(
            JSON.stringify({ error: { message: "session_id required" } }),
          );
          return;
        }
        const { restoreSessionSlot, saveSessionSlot } = await import(
          "./engineSlots.js"
        );
        const result =
          url.pathname.endsWith("/restore")
            ? await restoreSessionSlot(sessionId, fingerprint)
            : await saveSessionSlot(sessionId, fingerprint);
        res.writeHead(result.ok ? 200 : 404, {
          "content-type": "application/json",
        });
        res.end(JSON.stringify(result));
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/ysr/prefill-boost") {
        const body = await readJsonBody(req);
        const active = Boolean(body.active);
        const { writePrefillBoostActive } = await import("./engineSlots.js");
        writePrefillBoostActive(active);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ ok: true, active }));
        return;
      }

      if (req.method === "GET" && url.pathname === "/v1/ysr/auto/preview") {
        const q = (url.searchParams.get("q") || "").trim();
        const body: Record<string, unknown> = {
          messages: q ? [{ role: "user", content: q }] : [],
          tools: url.searchParams.get("tools") === "1" ? [{}] : undefined,
        };
        const intent = classifyAutoIntent(body);
        const models = discoverCatalogModels();
        const onlineOk =
          config.onlineEnabled && Boolean(onlineFromEnv());
        const job = {
          promptChars: q.length,
          wantsTools: requestWantsTools(body),
          wantsVision: false,
          qualityMode: config.qualityMode,
          jobFloorCtx: config.jobFloorCtx,
          intent: intent.intent,
          preferLocal: true,
          onlineAllowed: onlineOk,
        };
        const ranked = scoreCandidates(models, job).slice(0, 8);
        const pick = pickAutoRoute(models, job);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            intent,
            online_allowed: onlineOk,
            online_trusted: isOnlineSessionTrusted(),
            pick:
              pick?.kind === "local"
                ? {
                    kind: "local",
                    id: pick.candidate.model.id,
                    score: pick.candidate.score,
                    reasons: pick.candidate.reasons,
                  }
                : pick,
            ranked: ranked.map((c) => ({
              id: c.model.id,
              store: c.model.store,
              score: c.score,
              reasons: c.reasons,
            })),
          }),
        );
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/chat/completions") {
        const body = await readJsonBody(req);
        const requested = String(body.model || "ysr/auto").trim() || "ysr/auto";
        const isAuto =
          requested === "auto" || requested === "ysr/auto";
        const forceOnline =
          requested.startsWith("online/") ||
          String(body.ysr_route || "") === "online";
        const catalogOnly = isExplicitCatalogRequest(requested);
        let models = await discoverLocalModels({ catalogOnly });

        const intentInfo = classifyAutoIntent(body);
        const jobHints = {
          promptChars: promptChars(body),
          wantsTools: requestWantsTools(body),
          wantsVision: requestHasVision(body),
          qualityMode: config.qualityMode,
          jobFloorCtx: config.jobFloorCtx,
          intent: intentInfo.intent,
          preferLocal: true,
          onlineAllowed:
            config.onlineEnabled && Boolean(onlineFromEnv()),
        };

        let upstream: DiscoveredModel | null = null;
        let autoOnlineDenied = false;
        let routeHeaders: Record<string, string> = {
          "x-ysr-intent": intentInfo.intent,
        };

        if (isAuto && !forceOnline) {
          const pick = pickAutoRoute(models, jobHints);
          if (pick?.kind === "online") {
            logAutoRoute(
              `intent=${intentInfo.intent} → online score=${pick.score} (${pick.reasons.join(",")})`,
            );
            routeHeaders["x-ysr-route-reasons"] = pick.reasons.slice(0, 6).join(",");
            const ok = await forwardOnlineWithSessionTrust(
              config,
              body,
              res,
              routeHeaders,
            );
            if (ok) return;
            /* Denied / missing online — use best local (do not re-HITL online) */
            autoOnlineDenied = true;
            logAutoRoute("online denied or unavailable — falling back local");
            const localFallback = pickBest(models, {
              ...jobHints,
              onlineAllowed: false,
            });
            if (localFallback) {
              upstream = localFallback.model;
              routeHeaders["x-ysr-route"] = `engine/${upstream.id}`;
              routeHeaders["x-ysr-route-reasons"] = [
                "online_denied_local_fallback",
                ...localFallback.reasons.slice(0, 7),
              ].join(",");
              logAutoRoute(
                `local fallback ${upstream.id} score=${localFallback.score}`,
              );
            }
          } else if (pick?.kind === "local") {
            upstream = pick.candidate.model;
            routeHeaders["x-ysr-route"] = `engine/${upstream.id}`;
            routeHeaders["x-ysr-route-reasons"] = pick.candidate.reasons
              .slice(0, 8)
              .join(",");
            logAutoRoute(
              `intent=${intentInfo.intent} → local ${upstream.id} score=${pick.candidate.score}`,
            );
          } else {
            /* No pick — still try strongest local before any online escalation */
            const localOnly = pickBest(models, {
              ...jobHints,
              onlineAllowed: false,
            });
            if (localOnly) {
              upstream = localOnly.model;
              routeHeaders["x-ysr-route"] = `engine/${upstream.id}`;
              routeHeaders["x-ysr-route-reasons"] = localOnly.reasons
                .slice(0, 8)
                .join(",");
            }
          }
        } else if (!forceOnline) {
          upstream = resolveUpstream(models, requested);
          if (!upstream && isNamespacedModelId(requested)) {
            scanPeerModelStores({ force: true });
            models = await discoverLocalModels({ catalogOnly: false });
            upstream = resolveUpstream(models, requested);
          }
          if (!upstream && isNamespacedModelId(requested)) {
            res.writeHead(404, { "content-type": "application/json" });
            res.end(
              JSON.stringify({
                error: {
                  message: `Model not found: ${requested}`,
                  type: "invalid_request_error",
                  code: "model_not_found",
                },
              }),
            );
            return;
          }
          if (!upstream) {
            const best = pickBest(models, jobHints);
            upstream = best?.model || null;
          }
        }

        if (upstream && !forceOnline) {
          const engineTurn = upstream.store === "engine";
          let loadedContextSize: number | undefined;
          if (engineTurn) {
            const st = await loadEngineModel(
              upstream.id || upstream.localPath || "",
              {
                qualityMode: config.qualityMode,
                ...(config.jobFloorCtx && config.jobFloorCtx > 0
                  ? { contextSize: config.jobFloorCtx }
                  : {}),
              },
            );
            if (!st.running) {
              recordError(st.error || "engine load failed");
              res.writeHead(503, { "content-type": "application/json" });
              res.end(
                JSON.stringify({
                  error: {
                    message:
                      st.error ||
                      "Yodia Engine failed to load model (no LMS/Ollama required).",
                  },
                }),
              );
              return;
            }
            if (typeof st.contextSize === "number" && st.contextSize > 0) {
              loadedContextSize = st.contextSize;
            }
            upstream = {
              ...upstream,
              baseUrl: st.baseUrl,
              id: st.modelId || upstream.id,
            };
          }
          recordExactForward();
          if (engineTurn) beginEngineRequest();
          const ac = new AbortController();
          const onClientClose = () => {
            try {
              ac.abort();
            } catch {
              /* ignore */
            }
          };
          req.on("close", onClientClose);
          try {
            const catalogRow = engineTurn
              ? findCatalogModel(upstream.id) ||
                (upstream.localPath
                  ? resolveCatalogModel(upstream.localPath)
                  : null)
              : null;
            const glm47Style = catalogRow
              ? resolveCatalogGlm47StyleTools(catalogRow)
              : false;
            const upstreamRes = await forwardChatCompletions({
              upstream,
              body,
              apiKey: "local",
              signal: ac.signal,
              exactPath: engineTurn,
              reasoning: catalogRow
                ? resolveCatalogReasoning(catalogRow)
                : false,
            });
            const liveCtx =
              loadedContextSize ?? getEngineStatus().contextSize ?? undefined;
            if (typeof liveCtx === "number" && liveCtx > 0) {
              routeHeaders["x-ysr-context-window"] = String(liveCtx);
            }
            await pipeUpstreamResponse(
              upstreamRes,
              res,
              {
                ...routeHeaders,
                "x-ysr-route":
                  routeHeaders["x-ysr-route"] ||
                  `${upstream.store}/${upstream.id}`,
              },
              { glm47Style },
            );
          } finally {
            req.off("close", onClientClose);
            if (engineTurn) endEngineRequest();
          }
          return;
        }

        if (autoOnlineDenied || !config.onlineEnabled) {
          res.writeHead(403, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              error: {
                message: autoOnlineDenied
                  ? "Online route denied and no local model available for ysr/auto fallback."
                  : "No local model available and online routing is disabled. Pull a GGUF (models pull / pull-smoke) or set YSR_ONLINE_*.",
              },
            }),
          );
          return;
        }

        const ok = await forwardOnlineWithSessionTrust(
          config,
          body,
          res,
          routeHeaders,
        );
        if (ok) return;
        res.writeHead(403, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            error: {
              message:
                "Online route denied or confirmation timed out",
            },
          }),
        );
        return;
      }

      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "not found" } }));
    } catch (err) {
      recordError(err instanceof Error ? err.message : String(err));
      res.writeHead(500, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          error: {
            message: err instanceof Error ? err.message : String(err),
          },
        }),
      );
    }
  });
}

export function defaultConfig(): RouterConfig {
  return {
    host: process.env.YSR_HOST || "127.0.0.1",
    port: Number(process.env.YSR_PORT || 18765),
    qualityMode: parseQualityMode(process.env.YSR_QUALITY_MODE),
    jobFloorCtx: Number(process.env.YSR_JOB_FLOOR_CTX || 65536),
    onlineEnabled: process.env.YSR_ONLINE_ENABLED === "1",
    hitlDir: defaultHitlDir(),
    engineCacheDir:
      process.env.YSR_ENGINE_CACHE ||
      `${process.env.HOME || ""}/.yodia-smart-router/models`,
  };
}

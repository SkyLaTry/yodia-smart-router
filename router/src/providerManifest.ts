/**
 * Build OpenAI-compat model rows + harness provider model entries from catalog.
 *
 * Every advertised field is GGUF- or catalog-geometry driven. Catalog ids and
 * marketing names never change contextLength / reasoning / load policy.
 */
import {
  preferPrimaryCatalogModels,
  pruneMissingCatalogModels,
  readCatalog,
  type CatalogModel,
} from "./catalog.js";
import {
  readGgufMeta,
  ggufLooksReasoning,
  ggufLooksGlm47StyleTools,
} from "./gguf.js";
import {
  HARNESS_CTX_FLOOR,
  resolveModelMaxCtx,
} from "./contextPlan.js";
import { scanPeerModelStores } from "./discover.js";
import { getEngineStatus } from "./engineRuntime.js";
import { isMmprojGgufName } from "./lmsImport.js";

export type ProviderModelEntry = {
  id: string;
  name: string;
  contextLength?: number;
  reasoning?: boolean;
};

export type ProviderManifest = {
  provider_id: string;
  baseUrl: string;
  api: string;
  apiKey: string;
  models: ProviderModelEntry[];
  updated_at: string;
};

const DEFAULT_PROVIDER_CTX_CAP = 262_144;

function providerContextCap(): number {
  const cap = Number(process.env.YSR_PROVIDER_CTX_CAP || DEFAULT_PROVIDER_CTX_CAP);
  return Number.isFinite(cap) && cap > 0 ? cap : DEFAULT_PROVIDER_CTX_CAP;
}

/**
 * Advertised harness window for one Engine catalog row.
 * Prefer catalog → GGUF. Never invent 131k; unknown opens to the GGUF-less
 * ceiling then clamps to the provider cap (hardware still decides at load).
 */
export function resolveCatalogContextLength(m: CatalogModel): number {
  const cap = providerContextCap();
  let raw = m.context_length;
  if (!raw || raw <= 0) {
    try {
      raw = readGgufMeta(m.path).contextLength;
    } catch {
      raw = undefined;
    }
  }
  const modelMax = resolveModelMaxCtx(raw);
  /* Cap advertise at provider cap so harness UIs stay bounded; load path still
   * uses full GGUF max via planBestContext when YSR_PROVIDER_CTX_CAP is raised. */
  return Math.min(modelMax, cap);
}

/**
 * Reasoning flag for harness UIs — from GGUF chat template only.
 * Missing file / no template → false (safe default for any architecture).
 * Set YSR_SKIP_GGUF_REASONING=1 to skip header reads on /v1/models.
 */
export function resolveCatalogReasoning(m: CatalogModel): boolean {
  if (process.env.YSR_SKIP_GGUF_REASONING === "1") return false;
  try {
    return ggufLooksReasoning(readGgufMeta(m.path));
  } catch {
    return false;
  }
}

/** GLM-4.7 / Flint tool-template family — drives ExactPath salvage path. */
export function resolveCatalogGlm47StyleTools(m: CatalogModel): boolean {
  if (process.env.YSR_SKIP_GGUF_REASONING === "1") {
    /* Same skip as reasoning header reads on /v1/models hot path. */
    const p = (m.path || "").toLowerCase();
    return /(?:^|[/\\_.-])flint(?:[/\\_.-]|$)/i.test(p);
  }
  try {
    const meta = readGgufMeta(m.path);
    return ggufLooksGlm47StyleTools({
      architecture: meta.architecture,
      chatTemplate: meta.chatTemplate,
      path: m.path,
    });
  } catch {
    const p = (m.path || "").toLowerCase();
    return /(?:^|[/\\_.-])flint(?:[/\\_.-]|$)/i.test(p);
  }
}

/**
 * Advertised window for `ysr/auto`. Prefer the live ExactPath `n_ctx` so harness
 * TUI % matches the engine that will actually serve the turn. Fall back to the
 * harness floor — never the max catalog GGUF window (that made 66k look like 25%).
 */
export function resolveAutoContextLength(): number {
  const live = getEngineStatus().contextSize;
  if (typeof live === "number" && live > 0) return live;
  return HARNESS_CTX_FLOOR;
}

function friendlyName(m: CatalogModel): string {
  const role = m.role === "draft" ? " (draft)" : "";
  const gb = m.bytes ? ` · ${(m.bytes / 1024 ** 3).toFixed(1)}GiB` : "";
  return `${m.name || m.id}${role}${gb} · Yodia Engine`;
}

/** List Engine models for OpenAI `/v1/models`. Throttled peer-disk scan runs
 * by default so LMS/Ollama/AppData GGUFs register as Engine rows without those
 * apps running. Set `scanPeers: false` or `YSR_SCAN_PEERS=0` to skip. */
export function buildProviderModels(opts?: {
  includeDrafts?: boolean;
  port?: number;
  /** Import peer GGUF paths into the catalog (default true; TTL-throttled). */
  scanPeers?: boolean;
}): ProviderModelEntry[] {
  if (opts?.scanPeers !== false) {
    scanPeerModelStores();
  }
  pruneMissingCatalogModels();
  const includeDrafts = opts?.includeDrafts ?? true;
  const cat = readCatalog();
  const loadable = preferPrimaryCatalogModels(
    cat.models.filter(
      (m) =>
        !isMmprojGgufName(m.path) &&
        !isMmprojGgufName(m.id) &&
        (includeDrafts || m.role !== "draft"),
    ),
  );
  const out: ProviderModelEntry[] = [
    {
      id: "ysr/auto",
      name: "YSR auto",
      contextLength: resolveAutoContextLength(),
    },
  ];
  for (const m of loadable) {
    const contextLength = resolveCatalogContextLength(m);
    const reasoning = resolveCatalogReasoning(m);
    out.push({
      id: `engine/${m.id}`,
      name: friendlyName(m),
      contextLength,
      ...(reasoning ? { reasoning: true } : {}),
    });
  }
  return out;
}

export function buildProviderManifest(opts?: {
  port?: number;
  includeDrafts?: boolean;
}): ProviderManifest {
  const port = opts?.port ?? Number(process.env.YSR_PORT || 18765);
  return {
    provider_id: "yodia-smart-router",
    baseUrl: `http://127.0.0.1:${port}/v1`,
    api: "openai-completions",
    apiKey: "local",
    models: buildProviderModels(opts),
    updated_at: new Date().toISOString(),
  };
}

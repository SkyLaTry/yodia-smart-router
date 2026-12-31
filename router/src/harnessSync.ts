/**
 * Sync Yodia Smart Router provider + model list into harness homes.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildProviderManifest, type ProviderManifest } from "./providerManifest.js";
import { HARNESS_CTX_FLOOR } from "./contextPlan.js";
import { DEFAULT_IDLE_UNLOAD_SEC } from "./engineLifecycle.js";

export type HarnessKind =
  | "evo"
  | "pi"
  | "prime"
  | "hermes"
  | "openclaw"
  | "opencode"
  | "claude";

const DEFAULT_HOMES: Record<HarnessKind, string> = {
  evo: path.join(os.homedir(), ".evo", "agent"),
  pi: path.join(os.homedir(), ".pi", "agent"),
  prime: path.join(os.homedir(), ".prime", "agent"),
  hermes: path.join(os.homedir(), ".hermes"),
  openclaw: path.join(os.homedir(), ".openclaw"),
  opencode: path.join(os.homedir(), ".config", "opencode"),
  claude: path.join(os.homedir(), ".claude"),
};

function mcpEntry(manifest: ProviderManifest, routerRoot: string): object {
  const dist = path.join(routerRoot, "dist", "mcp", "src", "server.js");
  const port = String(new URL(manifest.baseUrl).port || 18765);
  if (fs.existsSync(dist)) {
    return {
      command: "node",
      args: [dist],
      env: {
        YSR_PORT: port,
        YSR_HITL_DIR: path.join(os.homedir(), ".yodia-smart-router", "hitl"),
        YSR_IDLE_UNLOAD_SEC: String(DEFAULT_IDLE_UNLOAD_SEC),
      },
    };
  }
  return {
    command: "npx",
    args: ["tsx", path.join(routerRoot, "mcp", "src", "server.ts")],
    env: {
      YSR_PORT: port,
      YSR_IDLE_UNLOAD_SEC: String(DEFAULT_IDLE_UNLOAD_SEC),
    },
  };
}

function syncPiLineage(
  home: string,
  manifest: ProviderManifest,
  routerRoot: string,
): string[] {
  const written: string[] = [];
  fs.mkdirSync(home, { recursive: true });
  const modelsPath = path.join(home, "models.json");
  let data: { providers?: Record<string, unknown> } = {};
  try {
    data = JSON.parse(fs.readFileSync(modelsPath, "utf8")) as typeof data;
  } catch {
    data = {};
  }
  const providers = (data.providers || {}) as Record<string, unknown>;
  providers["yodia-smart-router"] = {
    name: "Yodia Smart Router + Engine",
    baseUrl: manifest.baseUrl,
    api: manifest.api,
    apiKey: manifest.apiKey,
    /* LMS-safe local OpenAI-compat (EVO detectCompat / local-openai-compat) */
    compat: {
      supportsDeveloperRole: false,
      supportsReasoningEffort: false,
      supportsStore: false,
      supportsStrictMode: false,
      maxTokensField: "max_tokens",
    },
    models: manifest.models.map((m) => ({
      id: m.id,
      name: m.name,
      contextWindow: m.contextLength || HARNESS_CTX_FLOOR,
      maxTokens: 16384,
      ...(m.reasoning ? { reasoning: true } : {}),
    })),
  };
  data.providers = providers;
  fs.writeFileSync(modelsPath, JSON.stringify(data, null, 2) + "\n");
  written.push(modelsPath);

  const entry = mcpEntry(manifest, routerRoot);
  for (const rel of ["mcp.json", path.join(".evo", "mcp.json")]) {
    const p = path.join(home, rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    let mcp: { mcpServers?: Record<string, unknown> } = {};
    try {
      mcp = JSON.parse(fs.readFileSync(p, "utf8")) as typeof mcp;
    } catch {
      mcp = { mcpServers: {} };
    }
    const servers = mcp.mcpServers || {};
    servers["yodia-smart-router"] = entry;
    mcp.mcpServers = servers;
    fs.writeFileSync(p, JSON.stringify(mcp, null, 2) + "\n");
    written.push(p);
  }
  return written;
}

function syncDropIn(
  kind: HarnessKind,
  home: string,
  manifest: ProviderManifest,
  routerRoot: string,
): string[] {
  fs.mkdirSync(home, { recursive: true });
  const written: string[] = [];
  const snip = path.join(home, "yodia-smart-router.provider.json");
  fs.writeFileSync(
    snip,
    JSON.stringify(
      {
        ...manifest,
        mcp: mcpEntry(manifest, routerRoot),
      },
      null,
      2,
    ) + "\n",
  );
  written.push(snip);

  if (kind === "hermes") {
    const hint = path.join(home, "yodia-smart-router.hermes.yaml");
    const models = manifest.models.map((m) => `  - ${m.id}`).join("\n");
    fs.writeFileSync(
      hint,
      `# Merge into Hermes model config\nmodel:\n  provider: custom\n  base_url: ${manifest.baseUrl}\n  default: ysr/auto\n  api_key: local\n# Available Engine models:\n${models}\n`,
    );
    written.push(hint);
  }
  if (kind === "openclaw") {
    const p = path.join(home, "yodia-smart-router.openclaw.json");
    fs.writeFileSync(
      p,
      JSON.stringify(
        {
          providers: {
            "yodia-smart-router": {
              baseUrl: manifest.baseUrl,
              apiKey: "local",
              models: manifest.models,
            },
          },
          mcpServers: {
            "yodia-smart-router": mcpEntry(manifest, routerRoot),
          },
        },
        null,
        2,
      ) + "\n",
    );
    written.push(p);
  }
  if (kind === "opencode") {
    const p = path.join(home, "yodia-smart-router.opencode.json");
    fs.writeFileSync(
      p,
      JSON.stringify(
        {
          provider: {
            "yodia-smart-router": {
              npm: "@ai-sdk/openai-compatible",
              options: { baseURL: manifest.baseUrl, apiKey: "local" },
              models: Object.fromEntries(
                manifest.models.map((m) => [m.id, { name: m.name }]),
              ),
            },
          },
        },
        null,
        2,
      ) + "\n",
    );
    written.push(p);
  }
  if (kind === "claude") {
    const p = path.join(home, "yodia-smart-router.claude.md");
    fs.writeFileSync(
      p,
      `# Claude Code — Yodia Smart Router\n\nBase URL: ${manifest.baseUrl}\nAPI key: local\n\nModels:\n${manifest.models.map((m) => `- \`${m.id}\` — ${m.name}`).join("\n")}\n`,
    );
    written.push(p);
  }
  return written;
}

export function syncHarness(opts: {
  harness: HarnessKind;
  home?: string;
  routerRoot: string;
  port?: number;
  includeDrafts?: boolean;
}): { harness: HarnessKind; home: string; written: string[]; manifest: ProviderManifest } {
  const home = opts.home || DEFAULT_HOMES[opts.harness];
  const manifest = buildProviderManifest({
    port: opts.port,
    includeDrafts: opts.includeDrafts,
  });
  let written: string[];
  if (opts.harness === "evo" || opts.harness === "pi" || opts.harness === "prime") {
    written = syncPiLineage(home, manifest, opts.routerRoot);
  } else {
    written = syncDropIn(opts.harness, home, manifest, opts.routerRoot);
  }
  return { harness: opts.harness, home, written, manifest };
}

export function defaultHarnessHome(kind: HarnessKind): string {
  return DEFAULT_HOMES[kind];
}

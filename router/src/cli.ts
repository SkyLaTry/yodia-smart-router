#!/usr/bin/env node
import { readCatalog, scanAndRegisterGgufs, upsertCatalogModel, findCatalogModel } from "./catalog.js";
import { DRAFT_PROFILES, resolveDraftModel } from "./draft.js";
import { calibrateSketchDim } from "./math/calibrate.js";
import { pipelineMatmul, type Tensor } from "./math/sketch.js";
import { recordEstimateResult } from "./quality.js";
import {
  adoptEngineIfRunning,
  ensureEngineModel,
  formatEngineStatusSummary,
  getEngineStatus,
  probeRouterListening,
  stopEngine,
} from "./engineRuntime.js";
import {
  getIdleUnloadSec,
  loadEngineModel,
  unloadEngine,
} from "./engineLifecycle.js";
import { syncHarness, type HarnessKind } from "./harnessSync.js";
import { buildProviderManifest } from "./providerManifest.js";
import { scanPeerModelStores } from "./discover.js";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { readQualityStats } from "./quality.js";
import {
  describeResolvedLlamaBinary,
  engineBaseUrl,
  modelsDir,
  rankLlamaBinaries,
  resolveLlamaServerBinary,
  ysrHome,
} from "./paths.js";
import {
  importGgufPath,
  importLmStudioModels,
  importMagnitudeModels,
} from "./lmsImport.js";
import { pullModel, SMOKE_GGUF_URL } from "./pull.js";
import { createRouterServer, defaultConfig } from "./server.js";
import { loadYsrRouterEnv } from "./paths.js";
import { runLiveBench } from "./bench.js";
import {
  printEngineSelfTest,
  runEngineSelfTest,
} from "./engineSelfTest.js";
import {
  listEngineProfiles,
  profileModelEstimatePath,
} from "./engineProfile.js";
import { readGgufMeta, pickMatmulTensors } from "./gguf.js";
import { probePeerHealth } from "./discover.js";
import { probeHardware } from "./hardware.js";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";

/** Package root = this repository (staging checkout or installed clone). */
function packageRootFromCli(): string {
  // dist/router/src/cli.js → ../../../
  return path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
}

function readPkgVersion(root: string): string | null {
  try {
    const doc = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8")) as {
      version?: string;
    };
    return typeof doc.version === "string" ? doc.version : null;
  } catch {
    return null;
  }
}

function gitShort(root: string, rev: string): string | null {
  const r = spawnSync("git", ["-C", root, "rev-parse", "--short", rev], {
    encoding: "utf8",
  });
  if (r.status !== 0) return null;
  const s = String(r.stdout || "").trim();
  return s || null;
}

function runUpdateCheck(root: string): {
  updateAvailable: boolean;
  installed: string;
  latest: string;
  message: string;
} {
  const pkg = readPkgVersion(root) || "local";
  if (!existsSync(path.join(root, ".git"))) {
    return {
      updateAvailable: false,
      installed: pkg,
      latest: pkg,
      message: "Not a git checkout — pull upstream manually or reinstall via Yodia",
    };
  }
  spawnSync("git", ["-C", root, "fetch", "--quiet", "origin"], { encoding: "utf8" });
  const head = gitShort(root, "HEAD") || pkg;
  const remoteRef = (["origin/main", "origin/master", "origin/HEAD"] as const).find((r) => {
    const v = spawnSync("git", ["-C", root, "rev-parse", "--verify", r], {
      encoding: "utf8",
    });
    return v.status === 0;
  });
  const remote = (remoteRef && gitShort(root, remoteRef)) || head;
  // Only "behind" when origin has commits not in HEAD (local ahead ≠ update).
  let behind = false;
  if (remoteRef) {
    const count = spawnSync(
      "git",
      ["-C", root, "rev-list", "--count", `HEAD..${remoteRef}`],
      { encoding: "utf8" },
    );
    behind =
      count.status === 0 && Number.parseInt(String(count.stdout || "0").trim(), 10) > 0;
  }
  return {
    updateAvailable: behind,
    installed: head,
    latest: remote,
    message: behind
      ? `Update available (${head} → ${remote})`
      : `Up to date (${head})`,
  };
}

function runStandaloneUpdate(root: string): void {
  if (!existsSync(path.join(root, ".git"))) {
    console.error(
      "Standalone update needs a git clone of yodia-smart-router (no .git here).",
    );
    process.exit(1);
  }
  const fetch = spawnSync("git", ["-C", root, "fetch", "--quiet", "origin"], {
    encoding: "utf8",
    stdio: "inherit",
  });
  if (fetch.status !== 0) process.exit(fetch.status ?? 1);
  const pull = spawnSync("git", ["-C", root, "pull", "--ff-only"], {
    encoding: "utf8",
    stdio: "inherit",
  });
  if (pull.status !== 0) process.exit(pull.status ?? 1);
  const lock = existsSync(path.join(root, "package-lock.json"));
  const npmInstall = spawnSync(
    "npm",
    lock ? ["ci"] : ["install"],
    { cwd: root, encoding: "utf8", stdio: "inherit", shell: process.platform === "win32" },
  );
  if (npmInstall.status !== 0) process.exit(npmInstall.status ?? 1);
  const build = spawnSync("npm", ["run", "build"], {
    cwd: root,
    encoding: "utf8",
    stdio: "inherit",
    shell: process.platform === "win32",
  });
  if (build.status !== 0) process.exit(build.status ?? 1);
  const head = gitShort(root, "HEAD") || readPkgVersion(root) || "ok";
  console.log(`yodia-smart-router updated (${head})`);
}

function usage(): void {
  console.log(`yodia-smart-router — local-first router + Yodia Engine

Works WITHOUT LM Studio or Ollama. Downloads GGUFs into ~/.yodia-smart-router/models
and runs ExactPath via llama-server (auto-detected binary).

Usage:
  yodia-smart-router serve [--port N]
  yodia-smart-router models list
  yodia-smart-router models pull <gguf-url> [--id NAME]
  yodia-smart-router models pull-smoke
  yodia-smart-router models mark-draft <id>
  yodia-smart-router models import <path-to.gguf>   # register a GGUF by path (no copy)
  yodia-smart-router models import-lms [filter]     # scan ~/.lmstudio/models (no copy)
  yodia-smart-router models import-magnitude [filter] # scan ~/.magnitude/models (no copy)
  yodia-smart-router models import-ollama [filter]  # scan ~/.ollama/models blobs (no copy)
  yodia-smart-router models rescan-peers            # force LMS/Magnitude/Ollama/AppData disk import (no spawn)
  yodia-smart-router profile [model-id]         # GGUF dim EstimatePath profile
  yodia-smart-router bench [model-id]           # live tok/s + quality table
  yodia-smart-router research matmul
  yodia-smart-router engine status|start|stop|unload|test [model-id]
  yodia-smart-router engine update [--check]   # download ExactPath from YSR engine CDN
  yodia-smart-router engine moe-fit <model.gguf> [vram-GiB] [ram-GiB]
  yodia-smart-router engine caps
  yodia-smart-router harness sync <evo|pi|prime|hermes|openclaw|opencode|claude>
  yodia-smart-router update [--check]   # git fetch/pull + npm ci/build (standalone)
  yodia-smart-router doctor

Env:
  YSR_PORT YSR_ENGINE_PORT YSR_HOME YSR_LLAMA_SERVER YSR_ENGINE_CACHE
  YSR_ENGINE_RELEASE            # CDN base (default: SkyLaTry/yodia-smart-router latest/download)
  YSR_ENGINE_AUTO_UPDATE=0         # disable load-time CDN heal for unknown/too-old arches
  YSR_QUALITY_MODE YSR_JOB_FLOOR_CTX YSR_DRAFT_GGUF YSR_DRAFT_MODEL_ID
  YSR_PREFETCH YSR_PREFETCH_BYTES YSR_REPROFILE=1 YSR_WARMUP=0
  YSR_ENGINE_CTX=power|max|min  # power/max=VRAM-fit (default); min=65k agent preference
  YSR_JOB_FLOOR_CTX=65536       # harness job floor (clamped to GGUF max)
  YSR_CTX_CAP                   # optional hard cap; stale <65k healed when GGUF ≥65k
  YSR_CTX_STEP_DOWN=0           # disable health/OOM step-down (default on)
  YSR_CTX_STEP_DOWN_MAX=12      # dense ladder rungs toward PHYSICAL_CTX_FLOOR 8192
  YSR_HEALTH_HUNG_MS=25000 YSR_ENSURE_WALL_MS=300000
  YSR_BYTES_PER_TOKEN           # KV bytes/token; default is exact from GGUF
  YSR_GPU_BW_GIBS YSR_RAM_BW_GIBS YSR_DISK_BW_GIBS   # roofline overrides
  YSR_FIXED_MS_PER_TOKEN    # calibrated per-token graph cost (see engine roofline)
  YSR_IDLE_UNLOAD_SEC=600   # 0 = never idle-unload (default 10 min)
  YSR_SLOT_DISK_BUDGET_GB=8 # prune slots/.bin when over this (default 8)
  YSR_SLOT_DISK_TARGET_GB=7 # after prune, stop at ≤ this (default 7)
  YSR_FLASH_ATTN=0 to disable (default on for GPU best loads)
  YSR_FORCE_YE=1 YSR_TEST_MODEL YSR_TEST_UNLOAD=1
  YSR_DISABLE_THINKING=1
  YSR_ONLINE_ENABLED=1 YSR_ONLINE_BASE_URL YSR_ONLINE_API_KEY YSR_ONLINE_MODEL
  # OpenRouter Flint example:
  #   YSR_ONLINE_BASE_URL=https://openrouter.ai/api/v1
  #   YSR_ONLINE_MODEL=recursive/flint-v1.0:free
  #   YSR_ONLINE_HTTP_REFERER / YSR_ONLINE_APP_TITLE (attribution)
  YSR_FLINT_ALLOW_WEAK=1   # unsupported: load Flint GGUF without llama_model_flint
`);
}

async function main(): Promise<void> {
  /* All commands need router.env (YSR_LLAMA_SERVER / YSR_VISION / …) —
   * not only `serve`. Engine load/status otherwise ignore pins and mis-attach mmproj. */
  loadYsrRouterEnv();
  const args = process.argv.slice(2);
  const cmd = args[0] || "serve";
  if (cmd === "-h" || cmd === "--help" || cmd === "help") {
    usage();
    return;
  }

  if (cmd === "update") {
    const root = packageRootFromCli();
    const checkOnly = args.includes("--check");
    if (checkOnly) {
      const status = runUpdateCheck(root);
      console.log(
        JSON.stringify(
          {
            ok: true,
            update_available: status.updateAvailable,
            installed_version: status.installed,
            latest_version: status.latest,
            message: status.message,
            package_root: root,
          },
          null,
          2,
        ),
      );
      process.exit(status.updateAvailable ? 2 : 0);
    }
    runStandaloneUpdate(root);
    return;
  }

  if (cmd === "doctor") {
    await adoptEngineIfRunning();
    const bin = resolveLlamaServerBinary();
    const peers = await probePeerHealth();
    console.log(
      JSON.stringify(
        {
          home: ysrHome(),
          models_dir: modelsDir(),
          hardware: probeHardware(),
          llama_server: bin,
          llama_server_info: describeResolvedLlamaBinary(),
          llama_candidates: rankLlamaBinaries({ preferGpu: true }).slice(0, 8),
          peers,
          engine: getEngineStatus(),
          quality: readQualityStats(),
          profiles: listEngineProfiles().map((p) => ({
            modelId: p.modelId,
            acceptRate: p.acceptRate,
            architecture: p.architecture,
          })),
          catalog: readCatalog().models.map((m) => ({
            id: m.id,
            bytes: m.bytes,
            path: m.path,
            role: m.role || "target",
          })),
        },
        null,
        2,
      ),
    );
    return;
  }

  if (cmd === "models") {
    const sub = args[1] || "list";
    if (sub === "list") {
      scanAndRegisterGgufs();
      const cat = readCatalog();
      if (!cat.models.length) {
        console.log(
          "No Engine models yet. Pull one:\n  yodia-smart-router models pull-smoke\n  yodia-smart-router models pull <gguf-url>",
        );
        return;
      }
      for (const m of cat.models) {
        const mb = m.bytes ? `${(m.bytes / 1024 / 1024).toFixed(1)} MiB` : "?";
        const role = m.role || "target";
        console.log(`${m.id}\t${role}\t${mb}\t${m.path}`);
      }
      return;
    }
    if (sub === "mark-draft") {
      const id = args[2];
      if (!id) {
        console.error("Usage: models mark-draft <id>");
        process.exit(1);
      }
      const m = findCatalogModel(id);
      if (!m) {
        console.error(`Unknown model: ${id}`);
        process.exit(1);
      }
      upsertCatalogModel({ ...m, role: "draft" });
      console.log(`Marked ${id} as role=draft`);
      console.log(JSON.stringify(resolveDraftModel(null), null, 2));
      console.log("profiles:", JSON.stringify(DRAFT_PROFILES, null, 2));
      return;
    }
    if (sub === "import") {
      const p = args[2];
      if (!p) {
        console.error("Usage: models import <path-to.gguf> [--id NAME]");
        process.exit(1);
      }
      let id: string | undefined;
      const idIdx = args.indexOf("--id");
      if (idIdx >= 0) id = args[idIdx + 1];
      const row = importGgufPath(p, { id });
      const hw = probeHardware();
      let quant = null;
      try {
        const { recommendQuant } = await import("./quantRecommend.js");
        quant = recommendQuant({
          modelPath: row.path,
          vramBytes: hw.vramBytes,
          ramBytes: hw.ramBytes,
        });
      } catch {
        /* optional */
      }
      console.log(
        JSON.stringify(
          {
            imported: row.id,
            path: row.path,
            bytes: row.bytes,
            mmproj: row.mmproj_path || null,
            context_length: row.context_length,
            quant_recommend: quant,
          },
          null,
          2,
        ),
      );
      return;
    }
    if (sub === "import-lms") {
      const filterArg = args[2];
      const filter = filterArg ? new RegExp(filterArg, "i") : undefined;
      const added = importLmStudioModels({ filter });
      console.log(`Imported/updated ${added.length} GGUF(s) from LM Studio store`);
      for (const m of added) {
        const mb = m.bytes ? `${(m.bytes / 1024 / 1024).toFixed(0)} MiB` : "?";
        console.log(
          `${m.id}\t${m.role || "target"}\t${mb}\t${m.mmproj_path ? "mmproj" : ""}\t${m.path}`,
        );
      }
      return;
    }
    if (sub === "import-magnitude") {
      const filterArg = args[2];
      const filter = filterArg ? new RegExp(filterArg, "i") : undefined;
      const added = importMagnitudeModels({ filter });
      console.log(
        `Imported/updated ${added.length} GGUF(s) from Magnitude store`,
      );
      for (const m of added) {
        const mb = m.bytes ? `${(m.bytes / 1024 / 1024).toFixed(0)} MiB` : "?";
        console.log(
          `${m.id}\t${m.role || "target"}\t${mb}\t${m.mmproj_path ? "mmproj" : ""}\t${m.path}`,
        );
      }
      return;
    }
    if (sub === "rescan-peers") {
      const n = scanPeerModelStores({ force: true });
      const { readCatalog } = await import("./catalog.js");
      const cat = readCatalog();
      console.log(
        `peer-disk rescan: touched ${n} path(s); catalog now has ${cat.models.length} model(s)`,
      );
      for (const m of cat.models) {
        console.log(`${m.id}\t${m.path}`);
      }
      return;
    }
    if (sub === "import-ollama") {
      const filterArg = args[2];
      const filter = filterArg ? new RegExp(filterArg, "i") : undefined;
      const { importOllamaModels, ollamaRoot } = await import(
        "./ollamaImport.js"
      );
      const added = importOllamaModels({ filter });
      if (!added.length) {
        console.log(`No Ollama models found under ${ollamaRoot()}`);
        return;
      }
      console.log(`Imported/updated ${added.length} model(s) from Ollama`);
      for (const m of added) {
        const mb = m.bytes ? `${(m.bytes / 1024 / 1024).toFixed(0)} MiB` : "?";
        console.log(`${m.name}\t${mb}\t${m.path}`);
      }
      return;
    }
    if (sub === "pull-smoke") {
      console.log(`Pulling smoke GGUF → ${modelsDir()}`);
      const row = await pullModel({
        url: SMOKE_GGUF_URL,
        id: "tinyllama-1.1b-chat-q2k",
        name: "TinyLlama 1.1B Chat Q2_K (smoke)",
        onProgress: (p) => {
          if (p.total) {
            const pct = ((100 * p.bytes) / p.total).toFixed(0);
            process.stderr.write(`\r  ${pct}% (${p.bytes}/${p.total})`);
          }
        },
      });
      upsertCatalogModel({ ...row, role: "draft" });
      process.stderr.write("\n");
      console.log(`Installed engine/${row.id} (role=draft for speculative)`);
      return;
    }
    if (sub === "pull") {
      const url = args[2];
      if (!url) {
        console.error("Usage: models pull <gguf-url> [--id NAME]");
        process.exit(1);
      }
      let id: string | undefined;
      const idIdx = args.indexOf("--id");
      if (idIdx >= 0) id = args[idIdx + 1];
      console.log(`Downloading → ${modelsDir()}`);
      const row = await pullModel({
        url,
        id,
        onProgress: (p) => {
          if (p.total) {
            const pct = ((100 * p.bytes) / p.total).toFixed(0);
            process.stderr.write(`\r  ${pct}%`);
          }
        },
      });
      process.stderr.write("\n");
      console.log(`Installed engine/${row.id} (${row.path})`);
      return;
    }
    console.error(`Unknown models subcommand: ${sub}`);
    usage();
    process.exit(1);
  }

  if (cmd === "profile") {
    const id = args[1] || readCatalog().models[0]?.id;
    if (!id) {
      console.error("No model — pull-smoke first");
      process.exit(1);
    }
    const m = findCatalogModel(id);
    if (!m) {
      console.error(`Unknown model ${id}`);
      process.exit(1);
    }
    const meta = readGgufMeta(m.path);
    console.log(
      JSON.stringify(
        {
          architecture: meta.architecture,
          contextLength: meta.contextLength,
          blockCount: meta.blockCount,
          tensors: meta.tensorCount,
          matmul_candidates: pickMatmulTensors(meta, 5),
        },
        null,
        2,
      ),
    );
    const prof = profileModelEstimatePath(id, m.path, "verified");
    console.log(JSON.stringify(prof, null, 2));
    return;
  }

  if (cmd === "bench") {
    const id = args[1];
    const { rows, tablePath } = await runLiveBench({ modelId: id });
    console.log(JSON.stringify({ tablePath, rows }, null, 2));
    if (!rows[0]?.ok) process.exit(1);
    return;
  }

  if (cmd === "research") {
    const sub = args[1] || "matmul";
    if (sub === "matmul") {
      const rows = 16;
      const cols = 64;
      let s = 42;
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
      const cal = calibrateSketchDim(W, x, { qualityMode: "verified" });
      const pipe = pipelineMatmul(W, x, {
        sketchDim: cal.sketchDim,
        relBudget: 0.12,
      });
      recordEstimateResult(pipe.accepted, pipe.residual);
      console.log(JSON.stringify({ calibrate: cal, pipeline: pipe }, null, 2));
      return;
    }
    console.error(`Unknown research subcommand: ${sub}`);
    process.exit(1);
  }

  if (cmd === "engine") {
    const sub = args[1] || "status";
    if (sub === "status") {
      await adoptEngineIfRunning();
      const st = getEngineStatus();
      const routerUp = await probeRouterListening();
      for (const line of formatEngineStatusSummary(st, {
        routerUp,
        idleUnloadSec: getIdleUnloadSec(),
      })) {
        console.log(line);
      }
      console.log(JSON.stringify(st, null, 2));
      console.log(`baseUrl=${engineBaseUrl()}`);
      console.log(`llama-server=${resolveLlamaServerBinary() || "MISSING"}`);
      return;
    }
    if (sub === "test") {
      const modelId = args[2];
      const report = await runEngineSelfTest({ modelId });
      printEngineSelfTest(report);
      process.exit(report.ok ? 0 : 1);
    }
    if (sub === "update") {
      const {
        engineReleaseBaseUrl,
        engineReleaseUpdateAvailable,
        ensureEngineFromRelease,
        probeLlamaBuildNumber,
        readEngineReleaseStamp,
      } = await import("./engineRelease.js");
      const checkOnly = args.includes("--check");
      const base = engineReleaseBaseUrl();
      if (!base) {
        console.error(
          "Engine CDN disabled (YSR_ENGINE_RELEASE=0). Set YSR_ENGINE_RELEASE to a Release download base.",
        );
        process.exit(1);
      }
      if (checkOnly) {
        const avail = await engineReleaseUpdateAvailable();
        const stamp = readEngineReleaseStamp();
        console.log(
          JSON.stringify(
            {
              base,
              update_available: avail,
              stamp,
              local_build: resolveLlamaServerBinary()
                ? probeLlamaBuildNumber(resolveLlamaServerBinary()!)
                : null,
            },
            null,
            2,
          ),
        );
        process.exit(avail ? 0 : 0);
      }
      const force = args.includes("--force");
      const result = await ensureEngineFromRelease({ force });
      process.env.YSR_LLAMA_SERVER = result.path;
      console.log(
        JSON.stringify(
          {
            ok: true,
            reused: result.reused,
            path: result.path,
            accel: result.accel,
            assetUrl: result.assetUrl,
            build: probeLlamaBuildNumber(result.path),
            stamp: readEngineReleaseStamp(),
          },
          null,
          2,
        ),
      );
      return;
    }
    if (sub === "roofline") {
      const target = args[3] ? Number(args[3]) : undefined;
      const modelPath = args[2];
      if (!modelPath) {
        console.error("Usage: engine roofline <model.gguf> [target-tok/s]");
        process.exit(1);
      }
      const { rooflineReport } = await import("./rooflineReport.js");
      console.log(
        rooflineReport({ modelPath, targetTokensPerSecond: target }),
      );
      return;
    }
    if (sub === "calibrate") {
      const modelPath = args[2];
      if (!modelPath) {
        console.error("Usage: engine calibrate <model.gguf>");
        console.error("Measures storage bandwidth against a real model file.");
        process.exit(1);
      }
      const { calibrateDisk, readHostCalibration } = await import(
        "./hostCalibration.js"
      );
      const { bandwidthProfile, describeBandwidth } = await import("./roofline.js");

      const probe = calibrateDisk(modelPath);
      if (!probe) {
        console.error(`Could not measure storage against ${modelPath}`);
        process.exit(1);
      }
      console.log(
        `disk: ${probe.giBs.toFixed(2)} GiB/s over ` +
          `${(probe.bytesRead / 1024 ** 2).toFixed(0)} MiB in ` +
          `${probe.samplesGiBs.length} regions`,
      );
      console.log(
        `  samples: ${probe.samplesGiBs.map((r) => r.toFixed(2)).join(", ")}`,
      );
      if (!probe.cold) {
        console.log(
          "  every region was page-cached - not recorded, as this measures RAM.",
        );
      }
      const cal = readHostCalibration();
      console.log(`stored: ${JSON.stringify(cal)}`);
      console.log(describeBandwidth(bandwidthProfile({ refresh: true })));
      return;
    }
    if (sub === "moe-fit") {
      const modelPath = args[2];
      if (!modelPath) {
        console.error("Usage: engine moe-fit <model.gguf> [vram-GiB] [ram-GiB]");
        process.exit(1);
      }
      const { buildMoeFitReport, formatMoeFitReport } = await import(
        "./moeFitReport.js"
      );
      const { probeEngineBinaryCaps } = await import("./binaryCaps.js");
      const hw = probeHardware();
      const vramOverride = args[3] ? Number(args[3]) : undefined;
      const ramOverride = args[4] ? Number(args[4]) : undefined;
      const caps = probeEngineBinaryCaps();
      const report = buildMoeFitReport({
        modelPath,
        hw: {
          vramBytes: vramOverride ? vramOverride * 1024 ** 3 : hw.vramBytes,
          ramBytes: ramOverride ? ramOverride * 1024 ** 3 : hw.ramBytes,
        },
        moeCacheAvailable: caps.moeCache,
      });
      console.log(formatMoeFitReport(report));
      return;
    }
    if (sub === "caps") {
      const { probeEngineBinaryCaps } = await import("./binaryCaps.js");
      console.log(JSON.stringify(probeEngineBinaryCaps(), null, 2));
      return;
    }
    if (sub === "placement") {
      const modelPath = args[2];
      if (!modelPath) {
        console.error("Usage: engine placement <model.gguf> [vram-GiB] [ram-GiB]");
        process.exit(1);
      }
      const GIB = 1024 ** 3;
      const { readGgufMeta } = await import("./gguf.js");
      const { buildCensus } = await import("./tensorCensus.js");
      const { planPlacement, placementLaunchArgs } = await import("./placement.js");
      const { bandwidthProfile } = await import("./roofline.js");
      const { probeHardware } = await import("./hardware.js");

      const hw = probeHardware();
      const vram = args[3] ? Number(args[3]) * GIB : hw.vramBytes;
      const ram = args[4] ? Number(args[4]) * GIB : hw.ramBytes;
      const census = buildCensus(readGgufMeta(modelPath));
      const bw = bandwidthProfile();
      const p = planPlacement({
        census,
        capacity: { gpuBytes: vram, ramBytes: ram },
        bw,
      });

      const gib = (b: number) => (b / GIB).toFixed(2).padStart(8);
      console.log(`model        ${modelPath.split("/").pop()}`);
      console.log(`weights      ${gib(census.totalBytes)} GiB total`);
      console.log(`per token    ${gib(census.perTokenBytes)} GiB actually read`);
      console.log(
        `bandwidth    gpu=${bw.gpuGiBs.toFixed(0)} ram=${bw.ramGiBs.toFixed(1)} ` +
          `disk=${bw.diskGiBs.toFixed(1)} GiB/s`,
      );
      console.log("");
      console.log("role          bytes(GiB)   read/token(GiB)");
      for (const [role, v] of Object.entries(census.byRole)) {
        if (!v.count) continue;
        console.log(`${role.padEnd(12)} ${gib(v.bytes)}   ${gib(v.perToken)}`);
      }
      console.log("");
      console.log(`budget       vram=${(vram / GIB).toFixed(1)} ram=${(ram / GIB).toFixed(1)} GiB`);
      console.log(`placed       gpu=${gib(p.bytesByTier.gpu)} ram=${gib(p.bytesByTier.ram)} disk=${gib(p.bytesByTier.disk)} GiB`);
      console.log(`predicted    ${p.predictedTokensPerSecond.toFixed(1)} tok/s (weights only, no fixed graph cost)`);
      console.log(
        `orbit        seq=${p.orbit.predictedTokensPerSecond.toFixed(1)} ` +
          `warm=${p.orbit.warmedTokensPerSecond.toFixed(1)} ` +
          `pipe=${p.orbit.pipelinedTokensPerSecond.toFixed(1)} tok/s ` +
          `hide=${(p.orbit.hideRatio * 100).toFixed(0)}% ` +
          `beats=${p.orbit.beats.length}` +
          `${p.orbit.worthPipelining ? " — pipeline would hide transfer" : ""}`,
      );
      console.log(`evicted      ${p.evicted.length} tensors${p.fitless ? " — FITLESS, streaming from disk" : ""}`);
      const emitted = placementLaunchArgs(p);
      console.log(`args         ${emitted.length ? emitted.join(" ") : "(none — fully resident)"}`);
      return;
    }
    if (sub === "stop" || sub === "unload") {
      await unloadEngine("manual");
      console.log("Engine unloaded");
      return;
    }
    if (sub === "start" || sub === "load") {
      const modelId = args[2];
      if (!modelId) {
        console.error("Usage: engine start|load <model-id>");
        process.exit(1);
      }
      const st = await loadEngineModel(modelId);
      console.log(JSON.stringify(st, null, 2));
      if (!st.running) process.exit(1);
      return;
    }
    console.error(`Unknown engine subcommand: ${sub}`);
    usage();
    process.exit(1);
  }

  if (cmd === "harness") {
    const sub = args[1] || "sync";
    if (sub === "sync") {
      const kind = (args[2] || "evo") as HarnessKind;
      const allowed: HarnessKind[] = [
        "evo",
        "pi",
        "prime",
        "hermes",
        "openclaw",
        "opencode",
        "claude",
      ];
      if (!allowed.includes(kind)) {
        console.error(`Usage: harness sync <${allowed.join("|")}>`);
        process.exit(1);
      }
      const homeIdx = args.indexOf("--home");
      const home = homeIdx >= 0 ? args[homeIdx + 1] : undefined;
      const routerRoot = path.resolve(
        path.dirname(fileURLToPath(import.meta.url)),
        "../../..",
      );
      const result = syncHarness({
        harness: kind,
        home,
        routerRoot,
        port: Number(process.env.YSR_PORT || 18765),
      });
      console.log(
        JSON.stringify(
          {
            ok: true,
            harness: result.harness,
            home: result.home,
            written: result.written,
            models: result.manifest.models.map((m) => m.id),
          },
          null,
          2,
        ),
      );
      return;
    }
    console.error("Usage: harness sync <evo|pi|prime|hermes|openclaw|opencode|claude>");
    process.exit(1);
  }

  if (cmd !== "serve") {
    console.error(`Unknown command: ${cmd}`);
    usage();
    process.exit(1);
  }

  loadYsrRouterEnv();
  const cfg = defaultConfig();
  const portIdx = args.indexOf("--port");
  if (portIdx >= 0 && args[portIdx + 1]) {
    cfg.port = Number(args[portIdx + 1]);
  }
  const server = createRouterServer(cfg);
  server.listen(cfg.port, cfg.host, () => {
    console.log(
      `yodia-smart-router listening on http://${cfg.host}:${cfg.port}/v1`,
    );
    console.log(
      `quality=${cfg.qualityMode} online=${cfg.onlineEnabled ? "on" : "off"} engine=${engineBaseUrl()}`,
    );
    console.log(
      `llama-server=${resolveLlamaServerBinary() || "MISSING — pull still works; engine start needs a binary"}`,
    );
    /* Register peer-downloaded GGUFs once at boot (LMS/Ollama/AppData). */
    try {
      const n = scanPeerModelStores({ force: true });
      if (n > 0) {
        console.log(
          `peer-disk scan: registered/refreshed ${n} GGUF path(s)`,
        );
      }
    } catch (err) {
      console.warn("peer-disk scan skipped:", err);
    }
  });

  const shutdown = async () => {
    await stopEngine();
    server.close();
    process.exit(0);
  };
  process.on("SIGINT", () => void shutdown());
  process.on("SIGTERM", () => void shutdown());
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

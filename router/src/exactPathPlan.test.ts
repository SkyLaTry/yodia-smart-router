import assert from "node:assert/strict";
import { test } from "node:test";
import {
  planExactPath,
  planMoeCacheMiB,
  placementExpertsSpilled,
  mmapDisableLaunchArgs,
} from "./exactPathPlan.js";
import type { GgufMeta } from "./gguf.js";
import { buildCensus } from "./tensorCensus.js";
import { planPlacement } from "./placement.js";
import { bandwidthProfile } from "./roofline.js";

function fakeMeta(opts: {
  path: string;
  arch?: string;
  ctx?: number;
  layers?: number;
  moe?: boolean;
  weightBytes?: number;
}): GgufMeta {
  const layers = opts.layers ?? 32;
  const tensors = [];
  for (let i = 0; i < layers; i++) {
    tensors.push({
      name: `blk.${i}.attn_q.weight`,
      dims: [4096, 4096],
      type: 12,
      offset: BigInt(i * 1000),
    });
    if (opts.moe) {
      tensors.push({
        name: `blk.${i}.ffn_gate_exps.weight`,
        dims: [4096, 4096],
        type: 12,
        offset: BigInt(i * 1000 + 500),
      });
    } else {
      tensors.push({
        name: `blk.${i}.ffn_gate.weight`,
        dims: [4096, 4096],
        type: 12,
        offset: BigInt(i * 1000 + 500),
      });
    }
  }
  return {
    path: opts.path,
    version: 3,
    tensorCount: tensors.length,
    kvCount: 0,
    architecture: opts.arch || "llama",
    contextLength: opts.ctx ?? 262_144,
    blockCount: layers,
    embeddingLength: 4096,
    headCount: 32,
    headCountKv: 8,
    keyLength: 128,
    valueLength: 128,
    expertCount: opts.moe ? 64 : undefined,
    expertUsedCount: opts.moe ? 8 : undefined,
    tensors,
    bytes: opts.weightBytes ?? 8 * 1024 ** 3,
    dataOffset: 1024,
    alignment: 32,
  };
}

const gpu24 = {
  ramBytes: 64 * 1024 ** 3,
  vramBytes: 24 * 1024 ** 3,
  vramFreeBytes: 22 * 1024 ** 3,
  diskBytes: 500 * 1024 ** 3,
  cpuOnly: false,
};

test("dense small model: full GPU + large ctx on 24 GiB", () => {
  const meta = fakeMeta({
    path: "/m/dense-q4.gguf",
    ctx: 262_144,
    weightBytes: 4 * 1024 ** 3,
  });
  const p = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw: gpu24,
    placementEnabled: false,
  });
  assert.equal(p.modelMaxCtx, 262_144);
  assert.ok(p.contextSize >= 131_072, `ctx=${p.contextSize}`);
  // Soft power ceiling (default 174k) — not razor model-max.
  assert.ok(p.contextSize <= 174_763 + 512, `ctx=${p.contextSize}`);
  assert.equal(p.nGpuLayers, p.nLayers);
  assert.equal(p.expertsSpilled, false);
  assert.equal(p.moeCacheMiB, 0);
});

test("MoE with tiny VRAM spills experts and plans n-cpu-moe", () => {
  const meta = fakeMeta({
    path: "/m/moe.gguf",
    arch: "qwen3moe",
    moe: true,
    ctx: 131_072,
    layers: 16,
    weightBytes: 40 * 1024 ** 3,
  });
  const hw = {
    ...gpu24,
    vramBytes: 8 * 1024 ** 3,
    vramFreeBytes: 7 * 1024 ** 3,
  };
  const p = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw,
    placementEnabled: false,
    binaryCaps: {
      binary: "x",
      moeCache: true,
      nCpuMoe: true,
      overrideTensor: true,
      specTypes: true,
      kvQuant: true,
      loadMode: true,
      legacyNoMmap: false,
      chatTemplateFile: true,
      flintArch: false,
      jinjaHexEscapes: true,
      prismPrivatePacking: false,
      probed: true,
    },
  });
  assert.ok(p.geom.moe);
  assert.ok(p.moe);
  assert.ok(p.moe!.nCpuMoe > 0, `nCpuMoe=${p.moe!.nCpuMoe}`);
  assert.equal(p.expertsSpilled, true);
  assert.ok(p.moeArgs.includes("--n-cpu-moe"));
  assert.ok(p.moeCacheMiB >= 0);
  if (p.moeCacheMiB > 0) {
    assert.deepEqual(p.moeCacheArgs, ["--moe-cache", String(p.moeCacheMiB)]);
  }
});

test("mmapDisableLaunchArgs prefers --load-mode for Prism-style binaries", () => {
  assert.deepEqual(
    mmapDisableLaunchArgs({
      binary: "prism",
      moeCache: false,
      nCpuMoe: false,
      overrideTensor: true,
      specTypes: false,
      kvQuant: true,
      loadMode: true,
      legacyNoMmap: false,
      chatTemplateFile: false,
      flintArch: false,
      jinjaHexEscapes: false,
      prismPrivatePacking: true,
      probed: true,
    }),
    ["--load-mode", "none"],
  );
  assert.deepEqual(
    mmapDisableLaunchArgs({
      binary: "legacy",
      moeCache: false,
      nCpuMoe: false,
      overrideTensor: true,
      specTypes: false,
      kvQuant: true,
      loadMode: false,
      legacyNoMmap: true,
      chatTemplateFile: false,
      flintArch: false,
      jinjaHexEscapes: false,
      prismPrivatePacking: false,
      probed: true,
    }),
    ["--no-mmap"],
  );
  assert.deepEqual(
    mmapDisableLaunchArgs({
      binary: "neither",
      moeCache: false,
      nCpuMoe: false,
      overrideTensor: false,
      specTypes: false,
      kvQuant: false,
      loadMode: false,
      legacyNoMmap: false,
      chatTemplateFile: false,
      flintArch: false,
      jinjaHexEscapes: false,
      prismPrivatePacking: false,
      probed: true,
    }),
    [],
  );
  assert.deepEqual(mmapDisableLaunchArgs(null), ["--no-mmap"]);
});

test("planMoeCacheMiB requires spill + binary support", () => {
  assert.equal(
    planMoeCacheMiB({
      leftoverVramBytes: 4 * 1024 ** 3,
      expertsSpilled: true,
      moeCacheAvailable: false,
    }),
    0,
  );
  assert.ok(
    planMoeCacheMiB({
      leftoverVramBytes: 4 * 1024 ** 3,
      expertsSpilled: true,
      moeCacheAvailable: true,
    }) >= 64,
  );
  assert.equal(
    planMoeCacheMiB({
      leftoverVramBytes: 4 * 1024 ** 3,
      expertsSpilled: false,
      moeCacheAvailable: true,
    }),
    0,
  );
});

test("two different model max windows produce different fingerprints", () => {
  const a = planExactPath({
    meta: fakeMeta({ path: "/a.gguf", ctx: 65_536, weightBytes: 3 * 1024 ** 3 }),
    weightBytes: 3 * 1024 ** 3,
    hw: gpu24,
    placementEnabled: false,
  });
  const b = planExactPath({
    meta: fakeMeta({ path: "/b.gguf", ctx: 262_144, weightBytes: 3 * 1024 ** 3 }),
    weightBytes: 3 * 1024 ** 3,
    hw: gpu24,
    placementEnabled: false,
  });
  assert.notEqual(a.fingerprint, b.fingerprint);
  assert.equal(a.contextSize, 65_536);
  // Soft ceiling 174763 + 10% unused spare (not razor 262k).
  const soft = 174_763;
  assert.equal(
    b.contextSize,
    soft - Math.floor((soft - 65_536) * 0.1),
  );
});

test("contended free VRAM keeps soft mid-ladder (not 65k floor, not 262k)", () => {
  // 16 GiB weights + ~18 GiB free: soft ceiling + hybrid spill, not harness lock.
  // Fake census tensors are tiny — residency uses meta.bytes / KV math, not placement.
  const meta = fakeMeta({
    path: "/qwen-27b.gguf",
    ctx: 262_144,
    layers: 65,
    weightBytes: 16 * 1024 ** 3,
  });
  const hw = {
    ...gpu24,
    vramFreeBytes: 18 * 1024 ** 3,
  };
  const p = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw,
    jobFloorCtx: 65_536,
    lockContext: false,
    placementEnabled: false,
  });
  assert.ok(
    p.contextSize >= 100_000 && p.contextSize <= 174_763 + 512,
    `ctx should be soft mid-ladder, got ${p.contextSize}`,
  );
  assert.ok(
    p.contextSize > 65_536 + 512,
    `must not lock to 65k, got ${p.contextSize}`,
  );
  const grown = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw: { ...gpu24, vramFreeBytes: 22 * 1024 ** 3 },
    jobFloorCtx: 65_536,
    lockContext: false,
    placementEnabled: false,
  });
  assert.ok(
    grown.contextSize >= 100_000,
    `roomy host should reach ~120k+ soft window, got ${grown.contextSize}`,
  );
  assert.ok(
    grown.contextSize <= 174_763 + 512,
    `roomy host must stay under soft ceiling, got ${grown.contextSize}`,
  );
});

test("soft mid-ladder ctx when full-GPU weights fit above 65k", () => {
  // Smaller weights leave KV room for ≥131k under fake-meta KV rates.
  const meta = fakeMeta({
    path: "/mid-ladder.gguf",
    ctx: 262_144,
    layers: 32,
    weightBytes: 5 * 1024 ** 3,
  });
  const p = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw: { ...gpu24, vramFreeBytes: 23 * 1024 ** 3 },
    jobFloorCtx: 65_536,
    lockContext: false,
    placementEnabled: false,
  });
  assert.ok(
    p.contextSize >= 100_000,
    `expected soft mid-ladder ctx, got ${p.contextSize}`,
  );
  assert.equal(p.nGpuLayers, p.nLayers);
});

test("near-empty free VRAM does not claim -ngl N with all-RAM placement", () => {
  const meta = fakeMeta({
    path: "/qwen-starved.gguf",
    ctx: 262_144,
    layers: 65,
    weightBytes: 16 * 1024 ** 3,
  });
  const hw = {
    ...gpu24,
    vramFreeBytes: 200 * 1024 ** 2, // 0.2 GiB — post-OOM / Voicebox steal
  };
  const p = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw,
    jobFloorCtx: 65_536,
    lockContext: false,
    placementEnabled: true,
  });
  assert.ok(
    !p.placement || p.placement.bytesByTier.gpu <= 0,
    "expected no GPU weight budget",
  );
  assert.equal(p.nGpuLayers, 0);
});

test("model-max jobFloor (262k) soft-caps without stack overflow", () => {
  // Yodia may pass context_size = GGUF max as jobFloor with lockContext:false.
  // Soft residency must clamp under softCeiling — never lift nextCap via
  // Math.max(jobFloor, …) above the ceiling (infinite recurse → HTTP 500).
  const meta = fakeMeta({
    path: "/qwen-262k-floor.gguf",
    ctx: 262_144,
    layers: 40,
    weightBytes: 14 * 1024 ** 3,
  });
  const hw = {
    ...gpu24,
    vramFreeBytes: 8 * 1024 ** 3,
  };
  const p = planExactPath({
    meta,
    weightBytes: meta.bytes,
    hw,
    jobFloorCtx: 262_144,
    lockContext: false,
    placementEnabled: false,
  });
  assert.ok(
    p.contextSize <= 174_763 + 512,
    `must stay under soft ceiling, got ${p.contextSize}`,
  );
  assert.ok(p.contextSize >= 65_536, `ctx too small: ${p.contextSize}`);
});

test("lockContext pins job floor under power mode (Yodia chat warm)", () => {
  const prev = process.env.YSR_ENGINE_CTX;
  delete process.env.YSR_ENGINE_CTX;
  try {
    const locked = planExactPath({
      meta: fakeMeta({
        path: "/bonsai.gguf",
        ctx: 262_144,
        weightBytes: 8 * 1024 ** 3,
      }),
      weightBytes: 8 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: 65_536,
      lockContext: true,
      placementEnabled: false,
    });
    const grown = planExactPath({
      meta: fakeMeta({
        path: "/bonsai.gguf",
        ctx: 262_144,
        weightBytes: 8 * 1024 ** 3,
      }),
      weightBytes: 8 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: 65_536,
      lockContext: false,
      placementEnabled: false,
    });
    assert.equal(locked.contextSize, 65_536);
    assert.ok(
      grown.contextSize > 65_536,
      `unlocked should power-grow, got ${grown.contextSize}`,
    );
  } finally {
    if (prev === undefined) delete process.env.YSR_ENGINE_CTX;
    else process.env.YSR_ENGINE_CTX = prev;
  }
});

test("placementExpertsSpilled detects CPU expert tensors", () => {
  const meta = fakeMeta({
    path: "/m/moe2.gguf",
    moe: true,
    layers: 8,
    weightBytes: 30 * 1024 ** 3,
  });
  const census = buildCensus(meta);
  const placement = planPlacement({
    census,
    capacity: { gpuBytes: 2 * 1024 ** 3, ramBytes: 64 * 1024 ** 3 },
    bw: bandwidthProfile(),
  });
  assert.equal(placementExpertsSpilled(census, placement), true);
});

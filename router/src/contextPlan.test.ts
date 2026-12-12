import assert from "node:assert/strict";
import { test } from "node:test";
import {
  applyCtxFitHeadroom,
  buildContextStepDownLadder,
  CONTEXT_BUCKETS,
  DEFAULT_CTX_FIT_HEADROOM_RATIO,
  HARNESS_CTX_FLOOR,
  PHYSICAL_CTX_FLOOR,
  planBestContext,
  resolveEngineContextMode,
  shouldReloadEngineForContext,
} from "./contextPlan.js";

const gpu24 = {
  ramBytes: 64 * 1024 ** 3,
  vramBytes: 24 * 1024 ** 3,
  vramFreeBytes: 22 * 1024 ** 3,
  diskBytes: 500 * 1024 ** 3,
  cpuOnly: false,
};

function withCtxEnv<T>(value: string | undefined, fn: () => T): T {
  const prev = process.env.YSR_ENGINE_CTX;
  if (value === undefined) delete process.env.YSR_ENGINE_CTX;
  else process.env.YSR_ENGINE_CTX = value;
  try {
    return fn();
  } finally {
    if (prev === undefined) delete process.env.YSR_ENGINE_CTX;
    else process.env.YSR_ENGINE_CTX = prev;
  }
}

function withHeadroomEnv<T>(value: string | undefined, fn: () => T): T {
  const prev = process.env.YSR_CTX_FIT_HEADROOM_TOKENS;
  if (value === undefined) delete process.env.YSR_CTX_FIT_HEADROOM_TOKENS;
  else process.env.YSR_CTX_FIT_HEADROOM_TOKENS = value;
  try {
    return fn();
  } finally {
    if (prev === undefined) delete process.env.YSR_CTX_FIT_HEADROOM_TOKENS;
    else process.env.YSR_CTX_FIT_HEADROOM_TOKENS = prev;
  }
}

test("resolveEngineContextMode defaults to power", () => {
  assert.equal(resolveEngineContextMode({}), "power");
  assert.equal(resolveEngineContextMode({ YSR_ENGINE_CTX: "best" }), "power");
  assert.equal(resolveEngineContextMode({ YSR_ENGINE_CTX: "max" }), "max");
  assert.equal(resolveEngineContextMode({ YSR_ENGINE_CTX: "min" }), "min");
});

test("power default grows to VRAM-fit context (weights stay GPU-resident)", () => {
  withCtxEnv(undefined, () => {
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes: 8 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: HARNESS_CTX_FLOOR,
      bytesPerToken: 34735,
    });
    assert.ok(plan.contextSize > HARNESS_CTX_FLOOR, `ctx=${plan.contextSize}`);
    assert.ok(plan.contextSize <= plan.vramCap);
    assert.equal(plan.source, "vram_budget");
  });
});

test("min mode locks the harness floor", () => {
  withCtxEnv("min", () => {
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes: 4 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: HARNESS_CTX_FLOOR,
      bytesPerToken: 34735,
    });
    assert.equal(plan.contextSize, HARNESS_CTX_FLOOR);
    assert.equal(plan.source, "power_floor");
  });
});

test("growContext:false locks floor even under power mode (chat warm pin)", () => {
  withCtxEnv(undefined, () => {
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes: 8 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: HARNESS_CTX_FLOOR,
      bytesPerToken: 34735,
      growContext: false,
    });
    assert.equal(plan.contextSize, HARNESS_CTX_FLOOR);
    assert.equal(plan.source, "power_floor");
  });
});

test("growContext:false honors elevated job floor without VRAM power-grow", () => {
  withCtxEnv(undefined, () => {
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes: 4 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: 131072,
      bytesPerToken: 34735,
      growContext: false,
    });
    assert.equal(plan.contextSize, 131072);
  });
});

test("jobFloor above 65k still grows toward model max under VRAM", () => {
  withCtxEnv(undefined, () => {
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes: 4 * 1024 ** 3,
      hw: gpu24,
      jobFloorCtx: 262144,
      bytesPerToken: 34735,
    });
    assert.ok(plan.contextSize >= 131072, `ctx=${plan.contextSize}`);
    assert.equal(plan.source, "vram_budget");
  });
});

test("Bonsai-class applies 10% unused-window headroom under soft ceiling on 24 GiB", () => {
  withCtxEnv(undefined, () => {
    withHeadroomEnv(undefined, () => {
      const plan = planBestContext({
        modelMaxCtx: 262144,
        weightBytes: 3.54 * 1024 ** 3,
        hw: gpu24,
        jobFloorCtx: HARNESS_CTX_FLOOR,
        bytesPerToken: 34735,
      });
      // Soft ceiling 174763 — not razor 262k; then 10% unused spare.
      const soft = 174_763;
      const unused = soft - HARNESS_CTX_FLOOR;
      assert.equal(
        plan.contextSize,
        soft - Math.floor(unused * DEFAULT_CTX_FIT_HEADROOM_RATIO),
      );
      assert.ok(plan.contextSize >= 131_072);
      assert.ok(plan.vramCap >= soft);
    });
  });
});

test("fit headroom never drops below harness floor", () => {
  assert.equal(
    applyCtxFitHeadroom(HARNESS_CTX_FLOOR, HARNESS_CTX_FLOOR),
    HARNESS_CTX_FLOOR,
  );
  // 10% of unused (70k − floor) only — stays above the floor.
  assert.equal(
    applyCtxFitHeadroom(70_000, HARNESS_CTX_FLOOR),
    70_000 -
      Math.floor(
        (70_000 - HARNESS_CTX_FLOOR) * DEFAULT_CTX_FIT_HEADROOM_RATIO,
      ),
  );
  withHeadroomEnv("0", () => {
    assert.equal(applyCtxFitHeadroom(262_144, HARNESS_CTX_FLOOR), 262_144);
  });
});

test("shouldReloadEngineForContext tolerates llama-server align, not free-VRAM shrink", () => {
  // 232144 planned → live often 232192
  assert.equal(shouldReloadEngineForContext(232_192, 232_144), false);
  assert.equal(shouldReloadEngineForContext(232_144, 232_144), false);
  // Undersized vs harness floor growth
  assert.equal(shouldReloadEngineForContext(8_192, 65_536), true);
  // Live already at harness floor — keep (ensureEngineModel compares against
  // required floor, not VRAM-max plan, so 65k does not thrash-reload to 232k)
  assert.equal(shouldReloadEngineForContext(65_536, HARNESS_CTX_FLOOR), false);
  // Live larger than a free-VRAM-shrunken plan — do NOT kill mid-turn
  assert.equal(shouldReloadEngineForContext(232_192, 144_763), false);
});

test("missing modelMaxCtx does not invent 131k — leaves open for VRAM", () => {
  withCtxEnv(undefined, () => {
    withHeadroomEnv(undefined, () => {
      const plan = planBestContext({
        modelMaxCtx: 0,
        weightBytes: 3.54 * 1024 ** 3,
        hw: gpu24,
        bytesPerToken: 34735,
      });
      assert.ok(plan.modelMax > 131072, `modelMax=${plan.modelMax}`);
      // Soft power ceiling still applies on open modelMax; 10% unused spare.
      const soft = 174_763;
      const spareSoft = Math.floor(
        (soft - HARNESS_CTX_FLOOR) * DEFAULT_CTX_FIT_HEADROOM_RATIO,
      );
      assert.equal(plan.contextSize, soft - spareSoft);
      withHeadroomEnv("0", () => {
        const raw = planBestContext({
          modelMaxCtx: 0,
          weightBytes: 3.54 * 1024 ** 3,
          hw: gpu24,
          bytesPerToken: 34735,
        });
        // Absolute token headroom disabled — still soft-capped.
        assert.equal(raw.contextSize, soft);
      });
    });
  });
});

test("Qwen-class weights still keep full GPU fit with large context", () => {
  withCtxEnv(undefined, () => {
    const weightBytes = 17 * 1024 ** 3;
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes,
      hw: gpu24,
      bytesPerToken: 34735,
    });
    // KV + scratch + headroom must leave room for all weights on 24 GiB.
    const kv = plan.contextSize * plan.bytesPerToken;
    const used = weightBytes + kv + 1024 ** 3;
    assert.ok(used <= 24 * 1024 ** 3, `used=${used / 1024**3} GiB ctx=${plan.contextSize}`);
    assert.ok(plan.contextSize >= HARNESS_CTX_FLOOR);
  });
});

test("context never drops below the harness floor when the model allows it", () => {
  withCtxEnv(undefined, () => {
    const plan = planBestContext({
      modelMaxCtx: 262144,
      weightBytes: 20 * 1024 ** 3,
      hw: {
        ...gpu24,
        vramBytes: 12 * 1024 ** 3,
        vramFreeBytes: 10 * 1024 ** 3,
      },
      jobFloorCtx: HARNESS_CTX_FLOOR,
    });
    assert.ok(plan.contextSize >= HARNESS_CTX_FLOOR);
  });
});

test("buildContextStepDownLadder descends from planned to physical floor", () => {
  const ladder = buildContextStepDownLadder(262_144, PHYSICAL_CTX_FLOOR);
  assert.equal(ladder[0], 262_144);
  assert.equal(ladder[ladder.length - 1], PHYSICAL_CTX_FLOOR);
  assert.ok(ladder.includes(218_453));
  assert.ok(ladder.includes(131_072));
  assert.ok(ladder.includes(49_152), "dense mid rungs below 65k");
  assert.ok(ladder.includes(HARNESS_CTX_FLOOR));
  for (let i = 1; i < ladder.length; i++) {
    assert.ok(ladder[i]! < ladder[i - 1]!, `not descending at ${i}`);
  }
  assert.deepEqual(buildContextStepDownLadder(PHYSICAL_CTX_FLOOR), [
    PHYSICAL_CTX_FLOOR,
  ]);
  assert.ok(CONTEXT_BUCKETS.includes(262_144));
});

test("planBestContext respects ctxCap for step-down retries", () => {
  withCtxEnv(undefined, () => {
    withHeadroomEnv(undefined, () => {
      const plan = planBestContext({
        modelMaxCtx: 262144,
        weightBytes: 4 * 1024 ** 3,
        hw: gpu24,
        jobFloorCtx: HARNESS_CTX_FLOOR,
        ctxCap: 218_453,
        bytesPerToken: 34735,
      });
      assert.equal(
        plan.contextSize,
        218_453 -
          Math.floor(
            (218_453 - HARNESS_CTX_FLOOR) * DEFAULT_CTX_FIT_HEADROOM_RATIO,
          ),
      );
    });
  });
});

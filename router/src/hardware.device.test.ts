import assert from "node:assert/strict";
import { test } from "node:test";
import {
  applyVramSelfReloadCredit,
  probeHardwareFresh,
  VRAM_SELF_RELOAD_CREDIT_RATIO,
  vramFreeLooksReclaimed,
} from "./hardware.js";
import type { HardwareProbe } from "./hardware.js";

test("probeHardware honors YSR_VRAM_GB host inject", () => {
  const prev = process.env.YSR_VRAM_GB;
  const prevName = process.env.YSR_GPU_NAME;
  process.env.YSR_VRAM_GB = "12.5";
  process.env.YSR_GPU_NAME = "Test GPU";
  try {
    const hw = probeHardwareFresh();
    assert.equal(hw.cpuOnly, false);
    assert.ok(Math.abs(hw.vramBytes - 12.5 * 1024 ** 3) < 1);
    assert.equal(hw.vramSource, "env");
    assert.ok(hw.backend === "cuda" || hw.backend === "vulkan");
  } finally {
    if (prev == null) delete process.env.YSR_VRAM_GB;
    else process.env.YSR_VRAM_GB = prev;
    if (prevName == null) delete process.env.YSR_GPU_NAME;
    else process.env.YSR_GPU_NAME = prevName;
  }
});

test("probeHardware never leaves known GPU with zero VRAM", () => {
  const prev = process.env.YSR_VRAM_GB;
  process.env.YSR_VRAM_GB = "24";
  try {
    const hw = probeHardwareFresh();
    if (!hw.cpuOnly) {
      assert.ok(hw.vramBytes > 0);
    }
  } finally {
    if (prev == null) delete process.env.YSR_VRAM_GB;
    else process.env.YSR_VRAM_GB = prev;
  }
});

test("applyVramSelfReloadCredit lifts poisoned free after self-stop", () => {
  const starved: HardwareProbe = {
    ramBytes: 64 * 1024 ** 3,
    ramTotalBytes: 64 * 1024 ** 3,
    vramBytes: 24 * 1024 ** 3,
    vramFreeBytes: 3 * 1024 ** 3,
    diskBytes: 500 * 1024 ** 3,
    cpuOnly: false,
    backend: "cuda",
    gpuName: "RTX 3090",
    vramSource: "nvidia-smi",
  };
  assert.equal(vramFreeLooksReclaimed(starved), false);
  const credited = applyVramSelfReloadCredit(starved);
  assert.ok(
    (credited.vramFreeBytes ?? 0) >=
      starved.vramBytes * VRAM_SELF_RELOAD_CREDIT_RATIO - 1,
  );
  assert.equal(vramFreeLooksReclaimed(credited), true);
  const roomy = { ...starved, vramFreeBytes: 22 * 1024 ** 3 };
  assert.equal(applyVramSelfReloadCredit(roomy), roomy);
});

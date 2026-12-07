import assert from "node:assert/strict";
import { test } from "node:test";
import { probeHardwareFresh } from "./hardware.js";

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

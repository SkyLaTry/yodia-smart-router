import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { formatEngineStatusSummary } from "./engineRuntime.js";

describe("formatEngineStatusSummary", () => {
  it("explains idle ExactPath as normal, not broken", () => {
    const lines = formatEngineStatusSummary(
      {
        running: false,
        phase: "idle",
        port: 18766,
        baseUrl: "http://127.0.0.1:18766/v1",
        modelId: null,
        modelPath: null,
        pid: null,
        binary: null,
        hardware: {
          backend: "cuda",
          gpuName: "NVIDIA GeForce RTX 3090",
          vramBytes: 24e9,
          ramBytes: 48e9,
        },
      },
      { routerUp: true, idleUnloadSec: 600 },
    );
    assert.match(lines[0] || "", /idle/i);
    assert.match(lines[0] || "", /normal/i);
    assert.match(lines.join("\n"), /Router.*up/i);
    assert.match(lines.join("\n"), /RTX 3090/);
  });

  it("reports running resident with optional mmproj", () => {
    const lines = formatEngineStatusSummary(
      {
        running: true,
        phase: "running",
        port: 18766,
        baseUrl: "http://127.0.0.1:18766/v1",
        modelId: "Bonsai-27B-Q1_0",
        modelPath: "/models/Bonsai.gguf",
        pid: 123,
        binary: "/bin/llama-server",
        mmprojPath: "/models/mmproj.gguf",
      },
      { routerUp: true },
    );
    assert.match(lines[0] || "", /running/i);
    assert.match(lines[0] || "", /mmproj/i);
  });
});

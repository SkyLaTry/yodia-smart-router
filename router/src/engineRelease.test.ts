import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  isUnknownArchitectureLoadError,
  minBuildForArchitecture,
  parseGithubReleaseDownloadUrl,
} from "./engineRelease.js";
import { fatalEngineLoadErrorFromLog } from "./ggufCompat.js";

describe("engineRelease arch gates", () => {
  it("requires b12600+ for inkling2_loop and qwen35", () => {
    assert.equal(minBuildForArchitecture("inkling2_loop"), 12600);
    assert.equal(minBuildForArchitecture("qwen35"), 12600);
    assert.equal(minBuildForArchitecture("qwen3"), 12600);
    assert.equal(minBuildForArchitecture("llama"), null);
  });

  it("detects unknown-architecture load errors", () => {
    assert.equal(
      isUnknownArchitectureLoadError(
        "llama-server does not support architecture 'inkling2_loop' (binary too old)",
      ),
      true,
    );
    assert.equal(isUnknownArchitectureLoadError("out of memory"), false);
  });

  it("fatalEngineLoadErrorFromLog surfaces unknown architecture", () => {
    const log = [
      "--- engine start 2026-11-24T00:00:00.000Z model=Inkling ---",
      "E llama_model_load: error loading model: unknown model architecture: 'inkling2_loop'",
      "E srv  server_run_i: exiting due to model loading error",
    ].join("\n");
    const msg = fatalEngineLoadErrorFromLog(log);
    assert.ok(msg);
    assert.match(msg!, /inkling2_loop/);
    assert.match(msg!, /engine update/i);
  });

  it("parses GitHub latest/download and tagged download URLs", () => {
    assert.deepEqual(
      parseGithubReleaseDownloadUrl(
        "https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download/ysr-engine-linux-x64-cuda.tar.gz",
      ),
      {
        owner: "SkyLaTry",
        repo: "yodia-smart-router",
        tag: "latest",
        assetName: "ysr-engine-linux-x64-cuda.tar.gz",
      },
    );
    assert.deepEqual(
      parseGithubReleaseDownloadUrl(
        "https://github.com/SkyLaTry/yodia-smart-router/releases/download/v0.1.4/ysr-engine-linux-x64-cpu.tar.gz.sha256",
      ),
      {
        owner: "SkyLaTry",
        repo: "yodia-smart-router",
        tag: "v0.1.4",
        assetName: "ysr-engine-linux-x64-cpu.tar.gz.sha256",
      },
    );
    assert.equal(parseGithubReleaseDownloadUrl("https://example.com/x.tar.gz"), null);
  });
});

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  binaryMeetsHardNeeds,
  clearBinaryCapsCache,
  probeEngineBinaryCaps,
  resolveRealLlamaBinary,
  runtimeNeedsForGguf,
  scoreBinaryForNeeds,
} from "./binaryCaps.js";

test("resolveRealLlamaBinary follows ROOT= wrapper scripts", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-wrap-"));
  const root = path.join(tmp, "real");
  fs.mkdirSync(root);
  const elf = path.join(root, "llama-server");
  fs.writeFileSync(elf, "#!/bin/true\n");
  fs.chmodSync(elf, 0o755);
  const wrap = path.join(tmp, "prism-llama-server");
  fs.writeFileSync(
    wrap,
    `#!/usr/bin/env bash\nROOT="${root}"\nexec "$ROOT/llama-server" "$@"\n`,
  );
  fs.chmodSync(wrap, 0o755);
  assert.equal(resolveRealLlamaBinary(wrap), elf);
});

test("runtimeNeedsForGguf detects flint + hex + pq2 from path/arch/template", () => {
  const n = runtimeNeedsForGguf({
    architecture: "flint",
    chatTemplate: '{{ x | replace("\\x00", "") }}',
    path: "/models/Foo-PQ2_0.gguf",
  });
  assert.equal(n.flintArch, true);
  assert.equal(n.jinjaHexEscapes, true);
  assert.equal(n.prismPrivatePacking, true);
});

test("binaryMeetsHardNeeds fails closed for flint without flintArch cap", () => {
  const needs = runtimeNeedsForGguf({
    architecture: "flint",
    chatTemplate: "",
    path: "/models/flint.gguf",
  });
  assert.equal(needs.flintArch, true);
  assert.equal(
    binaryMeetsHardNeeds(
      {
        binary: "/tmp/x",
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
      },
      needs,
    ),
    false,
  );
  assert.equal(
    binaryMeetsHardNeeds(
      {
        binary: "/tmp/x",
        moeCache: false,
        nCpuMoe: false,
        overrideTensor: false,
        specTypes: false,
        kvQuant: false,
        loadMode: false,
        legacyNoMmap: false,
        chatTemplateFile: true,
        flintArch: true,
        jinjaHexEscapes: true,
        prismPrivatePacking: false,
        probed: true,
      },
      needs,
    ),
    true,
  );
});

test("scoreBinaryForNeeds prefers Prism for PQ2 and Flint-capable for flint", () => {
  const needs = {
    flintArch: true,
    jinjaHexEscapes: true,
    prismPrivatePacking: true,
  };
  const prism = {
    binary: "p",
    moeCache: true,
    nCpuMoe: true,
    overrideTensor: true,
    specTypes: true,
    kvQuant: true,
    loadMode: true,
    legacyNoMmap: false,
    chatTemplateFile: true,
    flintArch: true,
    jinjaHexEscapes: true,
    prismPrivatePacking: true,
    probed: true,
  };
  const stock = { ...prism, flintArch: false, prismPrivatePacking: false };
  assert.ok(scoreBinaryForNeeds(prism, needs) > scoreBinaryForNeeds(stock, needs));
  assert.equal(binaryMeetsHardNeeds(prism, needs), true);
  assert.equal(binaryMeetsHardNeeds(stock, needs), false);
});

test("probeEngineBinaryCaps finds Flint on Prism wrapper when present", () => {
  const home =
    process.env.YSR_HOME?.trim() ||
    path.join(process.env.HOME || "", ".yodia-smart-router");
  const prism = path.join(home, "bin", "prism-llama-server");
  if (!fs.existsSync(prism)) {
    return; /* host without Prism install */
  }
  clearBinaryCapsCache();
  const caps = probeEngineBinaryCaps(prism);
  assert.equal(caps.prismPrivatePacking, true);
  assert.equal(caps.flintArch, true, "wrapper must resolve to libllama with flint");
  assert.equal(caps.jinjaHexEscapes, true);
  assert.equal(caps.loadMode, true);
  assert.equal(caps.chatTemplateFile, true);
});

import assert from "node:assert/strict";
import { test } from "node:test";
import { classifyTensor, type TensorEntry } from "./tensorCensus.js";
import {
  orbitRanges,
  planOrbit,
  tropAdd,
  tropMul,
} from "./orbit.js";
import type { BandwidthProfile } from "./roofline.js";

const GIB = 1024 ** 3;
const BW: BandwidthProfile = {
  gpuGiBs: 700,
  ramGiBs: 22,
  diskGiBs: 1.5,
  pcieGiBs: 12,
  source: "env",
};

function t(
  name: string,
  bytes: number,
  amp: number,
  layer: number | null,
  fileOffset?: number,
): TensorEntry {
  return {
    name,
    bytes,
    amplification: amp,
    layer,
    role: classifyTensor(name),
    fileOffset,
  };
}

test("tropical ⊕ is max and ⊗ is plus", () => {
  assert.equal(tropAdd(3, 5), 5);
  assert.equal(tropMul(3, 5), 8);
});

test("a fully GPU-resident walk has no beats and no hide", () => {
  const tensors = [
    t("blk.0.ffn_down.weight", GIB, 1, 0),
    t("blk.1.ffn_down.weight", GIB, 1, 1),
  ];
  const assignment = new Map([
    ["blk.0.ffn_down.weight", "gpu" as const],
    ["blk.1.ffn_down.weight", "gpu" as const],
  ]);
  const o = planOrbit({ tensors, assignment, bw: BW });
  assert.equal(o.beats.length, 0);
  assert.equal(o.hideRatio, 0);
  assert.equal(o.worthPipelining, false);
});

test("pipeline is never slower than doing copy then compute", () => {
  const tensors = [
    t("blk.0.ffn_down.weight", 2 * GIB, 1, 0),
    t("blk.1.ffn_down.weight", 2 * GIB, 1, 1),
    t("blk.2.ffn_down.weight", 2 * GIB, 1, 2),
  ];
  const assignment = new Map([
    ["blk.0.ffn_down.weight", "disk" as const],
    ["blk.1.ffn_down.weight", "disk" as const],
    ["blk.2.ffn_down.weight", "disk" as const],
  ]);
  const o = planOrbit({ tensors, assignment, bw: BW });
  assert.equal(o.beats.length, 3);
  assert.ok(o.pipelinedSeconds <= o.sequentialSeconds + 1e-12);
});

test("when compute covers the next hop, most transfer hides", () => {
  /* Slow device, fast bus — the tropical bound that games used on CD. */
  const slow: BandwidthProfile = {
    ...BW,
    gpuGiBs: 0.5,
    pcieGiBs: 200,
    diskGiBs: 200,
  };
  const tensors = [
    t("blk.0.ffn_down.weight", GIB, 1, 0),
    t("blk.1.ffn_down.weight", GIB, 1, 1),
    t("blk.2.ffn_down.weight", GIB, 1, 2),
  ];
  const assignment = new Map([
    ["blk.0.ffn_down.weight", "ram" as const],
    ["blk.1.ffn_down.weight", "ram" as const],
    ["blk.2.ffn_down.weight", "ram" as const],
  ]);
  const o = planOrbit({ tensors, assignment, bw: slow });
  assert.ok(o.hideRatio >= 0.1);
  assert.equal(o.worthPipelining, true);
});

test("warming disk pages to RAM is the bound prefetch can chase", () => {
  const tensors = [t("blk.0.ffn_down.weight", 4 * GIB, 1, 0)];
  const assignment = new Map([["blk.0.ffn_down.weight", "disk" as const]]);
  const o = planOrbit({ tensors, assignment, bw: BW });
  assert.ok(o.warmedSeconds < o.sequentialSeconds);
  assert.ok(o.warmedTokensPerSecond > o.predictedTokensPerSecond);
});

test("beats walk layers in decode order, not eviction order", () => {
  const tensors = [
    t("blk.7.ffn_down.weight", GIB, 1, 7),
    t("blk.1.ffn_down.weight", GIB, 1, 1),
    t("token_embd.weight", GIB, 0.001, null),
  ];
  const assignment = new Map([
    ["blk.7.ffn_down.weight", "ram" as const],
    ["blk.1.ffn_down.weight", "ram" as const],
    ["token_embd.weight", "ram" as const],
  ]);
  const o = planOrbit({ tensors, assignment, bw: BW });
  assert.deepEqual(
    o.beats.map((b) => b.layer),
    [null, 1, 7],
  );
});

test("orbit ranges merge adjacent tensors in the same layer", () => {
  const tensors = [
    t("blk.0.ffn_up.weight", 100, 1, 0, 1000),
    t("blk.0.ffn_down.weight", 50, 1, 0, 1100),
    t("blk.2.ffn_down.weight", 80, 1, 2, 5000),
  ];
  const assignment = new Map([
    ["blk.0.ffn_up.weight", "ram" as const],
    ["blk.0.ffn_down.weight", "ram" as const],
    ["blk.2.ffn_down.weight", "disk" as const],
  ]);
  const ranges = orbitRanges(tensors, assignment);
  assert.equal(ranges.length, 2);
  assert.equal(ranges[0]!.offset, 1000);
  assert.equal(ranges[0]!.bytes, 150);
  assert.equal(ranges[1]!.offset, 5000);
});

test("orbit ranges respect a byte budget and skip GPU tensors", () => {
  const tensors = [
    t("blk.0.ffn_down.weight", 1000, 1, 0, 0),
    t("blk.1.ffn_down.weight", 1000, 1, 1, 2000),
  ];
  const assignment = new Map([
    ["blk.0.ffn_down.weight", "gpu" as const],
    ["blk.1.ffn_down.weight", "ram" as const],
  ]);
  const ranges = orbitRanges(tensors, assignment, { maxBytes: 400 });
  assert.equal(ranges.length, 1);
  assert.equal(ranges[0]!.offset, 2000);
  assert.equal(ranges[0]!.bytes, 400);
});

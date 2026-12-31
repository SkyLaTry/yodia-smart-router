import test from "node:test";
import assert from "node:assert/strict";
import { classifyTensor, type Census, type TensorEntry } from "./tensorCensus.js";
import {
  compressPatterns,
  placementLaunchArgs,
  planPlacement,
} from "./placement.js";
import type { BandwidthProfile } from "./roofline.js";

const GIB = 1024 ** 3;
const BW: BandwidthProfile = {
  gpuGiBs: 741,
  ramGiBs: 22,
  diskGiBs: 3.5,
  pcieGiBs: 12,
  source: "env",
};

function census(tensors: TensorEntry[]): Census {
  let totalBytes = 0;
  let perTokenBytes = 0;
  for (const t of tensors) {
    totalBytes += t.bytes;
    perTokenBytes += t.bytes * t.amplification;
  }
  return { tensors, totalBytes, perTokenBytes, byRole: {} as Census["byRole"] };
}

function tensor(
  name: string,
  bytes: number,
  amplification: number,
  layer: number | null,
): TensorEntry {
  return { name, bytes, amplification, layer, role: classifyTensor(name) };
}

test("tensor roles are derived from names, not an architecture allowlist", () => {
  assert.equal(classifyTensor("token_embd.weight"), "embedding");
  assert.equal(classifyTensor("output.weight"), "output");
  assert.equal(classifyTensor("blk.3.attn_k.weight"), "attention");
  assert.equal(classifyTensor("blk.3.ffn_down.weight"), "ffn_dense");
  assert.equal(classifyTensor("blk.3.ffn_down_exps.weight"), "expert");
  assert.equal(classifyTensor("blk.3.ffn_gate_inp.weight"), "router");
  assert.equal(classifyTensor("blk.0.ssm_conv1d.weight"), "recurrent");
  assert.equal(classifyTensor("blk.0.attn_norm.weight"), "norm");
  /* A leaf never seen before must not be silently treated as free. */
  assert.equal(classifyTensor("blk.0.some_future_thing.weight"), "other");
});

test("the gathered embedding table is evicted before any read weight", () => {
  const c = census([
    tensor("token_embd.weight", 2 * GIB, 1 / 150000, null),
    tensor("blk.0.ffn_down.weight", 2 * GIB, 1, 0),
    tensor("blk.1.ffn_down.weight", 2 * GIB, 1, 1),
  ]);
  const p = planPlacement({
    census: c,
    capacity: { gpuBytes: 4 * GIB, ramBytes: 64 * GIB },
    bw: BW,
  });
  assert.equal(p.assignment.get("token_embd.weight"), "ram");
  assert.equal(p.assignment.get("blk.0.ffn_down.weight"), "gpu");
  assert.equal(p.assignment.get("blk.1.ffn_down.weight"), "gpu");
});

test("routed experts are evicted before dense weights", () => {
  const c = census([
    tensor("blk.0.attn_qkv.weight", 1 * GIB, 1, 0),
    tensor("blk.1.attn_qkv.weight", 1 * GIB, 1, 1),
    tensor("blk.0.ffn_down_exps.weight", 8 * GIB, 8 / 384, 0),
    tensor("blk.1.ffn_down_exps.weight", 8 * GIB, 8 / 384, 1),
  ]);
  const p = planPlacement({
    census: c,
    capacity: { gpuBytes: 3 * GIB, ramBytes: 64 * GIB },
    bw: BW,
  });
  assert.equal(p.assignment.get("blk.0.attn_qkv.weight"), "gpu");
  assert.equal(p.assignment.get("blk.1.attn_qkv.weight"), "gpu");
  assert.equal(p.assignment.get("blk.0.ffn_down_exps.weight"), "ram");
  assert.equal(p.bytesByTier.gpu, 2 * GIB);
});

test("amplification ordering beats layer-index packing on a MoE", () => {
  const tensors: TensorEntry[] = [];
  for (let i = 0; i < 8; i++) {
    tensors.push(tensor(`blk.${i}.attn_qkv.weight`, 0.5 * GIB, 1, i));
    tensors.push(tensor(`blk.${i}.ffn_down_exps.weight`, 4 * GIB, 8 / 384, i));
  }
  const c = census(tensors);
  const cap = { gpuBytes: 4 * GIB, ramBytes: 128 * GIB };
  const smart = planPlacement({ census: c, capacity: cap, bw: BW });

  /* Layer-index packing: fill with whole low-numbered layers instead. */
  let used = 0;
  let naiveTraffic = { gpu: 0, host: 0 };
  for (let i = 0; i < 8; i++) {
    const layerBytes = 0.5 * GIB + 4 * GIB;
    const onGpu = used + layerBytes <= cap.gpuBytes;
    if (onGpu) used += layerBytes;
    const traffic = 0.5 * GIB * 1 + 4 * GIB * (8 / 384);
    if (onGpu) naiveTraffic.gpu += traffic;
    else naiveTraffic.host += traffic;
  }
  const naiveSeconds =
    naiveTraffic.gpu / (BW.gpuGiBs * GIB) + naiveTraffic.host / (BW.ramGiBs * GIB);

  assert.ok(
    smart.secondsPerToken < naiveSeconds,
    `amplification placement ${smart.secondsPerToken.toExponential(2)}s should beat ` +
      `layer packing ${naiveSeconds.toExponential(2)}s`,
  );
});

test("layers are placed whole so tokens do not cross devices mid-layer", () => {
  const tensors: TensorEntry[] = [];
  for (let i = 0; i < 4; i++) {
    tensors.push(tensor(`blk.${i}.attn_q.weight`, 1 * GIB, 1, i));
    tensors.push(tensor(`blk.${i}.ffn_down.weight`, 1 * GIB, 1, i));
  }
  const p = planPlacement({
    census: census(tensors),
    /* Deliberately a budget that a first-fit would fragment across layers. */
    capacity: { gpuBytes: 5 * GIB, ramBytes: 64 * GIB },
    bw: BW,
  });
  for (let i = 0; i < 4; i++) {
    const a = p.assignment.get(`blk.${i}.attn_q.weight`);
    const b = p.assignment.get(`blk.${i}.ffn_down.weight`);
    assert.equal(a, b, `layer ${i} split across devices`);
  }
});

test("weights beyond GPU and RAM spill to disk and mark the plan fitless", () => {
  const tensors: TensorEntry[] = [];
  for (let i = 0; i < 10; i++) {
    tensors.push(tensor(`blk.${i}.ffn_down.weight`, 10 * GIB, 1, i));
  }
  const p = planPlacement({
    census: census(tensors),
    capacity: { gpuBytes: 20 * GIB, ramBytes: 30 * GIB },
    bw: BW,
  });
  assert.equal(p.fitless, true);
  assert.equal(p.bytesByTier.gpu, 20 * GIB);
  assert.equal(p.bytesByTier.ram, 30 * GIB);
  assert.equal(p.bytesByTier.disk, 50 * GIB);
});

test("cpuOnly keeps nothing on the GPU", () => {
  const p = planPlacement({
    census: census([tensor("blk.0.ffn_down.weight", GIB, 1, 0)]),
    capacity: { gpuBytes: 24 * GIB, ramBytes: 64 * GIB },
    bw: BW,
    cpuOnly: true,
  });
  assert.equal(p.bytesByTier.gpu, 0);
  assert.equal(p.assignment.get("blk.0.ffn_down.weight"), "ram");
});

test("patterns collapse per-layer tensors into few regexes", () => {
  const names = ["token_embd.weight"];
  for (let i = 20; i < 64; i++) names.push(`blk.${i}.ffn_down.weight`);
  const pats = compressPatterns(names);
  assert.equal(pats.length, 2, "one standalone plus one collapsed layer set");
  assert.ok(pats.some((p) => p.includes("token_embd")));
  assert.ok(pats.some((p) => /blk\\\.\(20\|21\|/.test(p)));
});

test("launch args pin evicted tensors to CPU", () => {
  const c = census([
    tensor("token_embd.weight", 2 * GIB, 1 / 150000, null),
    tensor("blk.0.ffn_down.weight", GIB, 1, 0),
  ]);
  const p = planPlacement({
    census: c,
    capacity: { gpuBytes: 2 * GIB, ramBytes: 64 * GIB },
    bw: BW,
  });
  const args = placementLaunchArgs(p);
  assert.equal(args[0], "-ot");
  assert.match(args[1]!, /token_embd/);
  assert.match(args[1]!, /=CPU/);
});

test("a fully resident model needs no overrides", () => {
  const p = planPlacement({
    census: census([tensor("blk.0.ffn_down.weight", GIB, 1, 0)]),
    capacity: { gpuBytes: 24 * GIB, ramBytes: 64 * GIB },
    bw: BW,
  });
  assert.deepEqual(placementLaunchArgs(p), []);
});

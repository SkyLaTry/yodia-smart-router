import assert from "node:assert/strict";
import { test } from "node:test";
import {
  fatalEngineLoadErrorFromLog,
  inspectGgufRuntimeCompat,
  looksLikePrismPrivatePacking,
  packingHintFromName,
} from "./ggufCompat.js";
import type { GgufMeta } from "./gguf.js";

function meta(partial: Partial<GgufMeta> & { path: string }): GgufMeta {
  return {
    version: 3,
    tensorCount: partial.tensors?.length || 0,
    kvCount: 0,
    tensors: [],
    bytes: 0,
    dataOffset: 0,
    alignment: 32,
    ...partial,
  };
}

test("packingHintFromName detects PQ2_0 / PTQ1_0", () => {
  assert.equal(
    packingHintFromName("Ternary-Bonsai-2-27B-Abliterated-v2-PQ2_0-MTP.gguf"),
    "PQ2_0",
  );
  assert.ok(looksLikePrismPrivatePacking("foo-PTQ1_0-bar.gguf"));
  assert.equal(packingHintFromName("Bonsai-27B-Q1_0.gguf"), null);
});

test("inspectGgufRuntimeCompat refuses ggml type 142", () => {
  const r = inspectGgufRuntimeCompat(
    meta({
      path: "/m/model.gguf",
      tensors: [
        { name: "output.weight", dims: [1, 1], type: 142, offset: 0n },
        { name: "blk.0.attn_norm.weight", dims: [1], type: 0, offset: 0n },
      ],
    }),
  );
  assert.equal(r.ok, false);
  assert.equal(r.packing, "PQ2_0");
  assert.ok(r.message && /Prism/i.test(r.message));
});

test("inspectGgufRuntimeCompat accepts ordinary types", () => {
  const r = inspectGgufRuntimeCompat(
    meta({
      path: "/m/Bonsai-27B-Q1_0.gguf",
      tensors: [
        { name: "output.weight", dims: [1, 1], type: 41, offset: 0n },
      ],
    }),
  );
  assert.equal(r.ok, true);
});

test("fatalEngineLoadErrorFromLog catches type 142", () => {
  const msg = fatalEngineLoadErrorFromLog(
    "E gguf_init_from_reader: tensor 'output.weight' has invalid ggml type 142. should be in [0, 43)\n" +
      "E srv  llama_server: exiting due to model loading error\n",
  );
  assert.ok(msg && /PQ2_0/.test(msg));
});

test("fatalEngineLoadErrorFromLog ignores older PQ2 when latest start is clean", () => {
  const log =
    "--- engine start 2026-01-01 model=PQ2_0 ---\n" +
    "invalid ggml type 142. should be in [0, 43)\n" +
    "exiting due to model loading error\n" +
    "--- engine start 2026-01-02 model=tinyllama ---\n" +
    "loading model '/m/tinyllama.gguf'\n" +
    "initializing, n_slots = 1\n";
  assert.equal(fatalEngineLoadErrorFromLog(log), null);
});

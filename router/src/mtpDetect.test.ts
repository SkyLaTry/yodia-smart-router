import assert from "node:assert/strict";
import test from "node:test";
import { ggufHasInModelMtp, pathLooksMtp, planMtpForTarget } from "./mtpDetect.js";

test("pathLooksMtp matches MTP filenames", () => {
  assert.equal(pathLooksMtp("/m/Qwen3.6-27B-UD-Q4_K_XL-mtp.gguf"), true);
  assert.equal(pathLooksMtp("/m/mtp-gemma-4-12B-it.gguf"), true);
  assert.equal(pathLooksMtp("/models/MTP/gemma-head.gguf"), true);
  assert.equal(pathLooksMtp("/m/Qwen3.6-27B-Q4_K_M.gguf"), false);
});

test("ggufHasInModelMtp uses nextn + tensors", () => {
  assert.equal(
    ggufHasInModelMtp({
      path: "/m/qwen.gguf",
      nextnPredictLayers: 1,
      tensors: [],
    }),
    true,
  );
  assert.equal(
    ggufHasInModelMtp({
      path: "/m/qwen.gguf",
      tensors: [{ name: "mtp.0.weight", dims: [1, 1], type: 0, offset: 0n }],
    }),
    true,
  );
  assert.equal(
    ggufHasInModelMtp({
      path: "/m/qwen.gguf",
      tensors: [{ name: "blk.0.attn_q.weight", dims: [1, 1], type: 0, offset: 0n }],
    }),
    false,
  );
});

test("planMtpForTarget respects YSR_MTP=0", () => {
  const prev = process.env.YSR_MTP;
  process.env.YSR_MTP = "0";
  try {
    const r = planMtpForTarget("/m/Qwen3.6-27B-mtp.gguf");
    assert.equal(r.enable, false);
  } finally {
    if (prev === undefined) delete process.env.YSR_MTP;
    else process.env.YSR_MTP = prev;
  }
});

test("planMtpForTarget enables on MTP filename without reading file", () => {
  const prev = process.env.YSR_MTP;
  delete process.env.YSR_MTP;
  try {
    const r = planMtpForTarget("/nonexistent/Qwen3.6-27B-mtp.gguf");
    assert.equal(r.enable, true);
    assert.equal(r.inModel, true);
    assert.equal(r.draftPath, null);
  } finally {
    if (prev === undefined) delete process.env.YSR_MTP;
    else process.env.YSR_MTP = prev;
  }
});

import assert from "node:assert/strict";
import { test } from "node:test";
import { detectQuantTier } from "./quantRecommend.js";

test("detectQuantTier reads filename quant", () => {
  assert.equal(detectQuantTier("/m/Bonsai-27B-Q1_0.gguf"), "Q1_0");
  assert.equal(detectQuantTier("/m/Qwen3-8B-Q4_K_M.gguf"), "Q4_K_M");
  assert.equal(detectQuantTier("/m/model-IQ4_XS.gguf"), "IQ4_XS");
});

import assert from "node:assert/strict";
import { test } from "node:test";
import { draftCompatible, normalizeArchFamily } from "./modelArch.js";

test("normalizeArchFamily collapses qwen* and llama*", () => {
  assert.equal(normalizeArchFamily("qwen3"), "qwen");
  assert.equal(normalizeArchFamily("qwen35"), "qwen");
  assert.equal(normalizeArchFamily("llama"), "llama");
  assert.equal(normalizeArchFamily("tinyllama"), "llama");
  assert.equal(normalizeArchFamily("mistral"), "mistral");
  assert.equal(normalizeArchFamily("gemma2"), "gemma");
  assert.equal(normalizeArchFamily("olmoe"), "olmo");
  assert.equal(normalizeArchFamily("granite"), "granite");
  /* Unknown arch stays itself — no silent remapping to a popular family. */
  assert.equal(normalizeArchFamily("my-novel-arch-v2"), "mynovelarchv2");
});

test("draftCompatible rejects cross-family by filename fallback", () => {
  assert.equal(
    draftCompatible("/m/Bonsai-27B.gguf", "/m/tinyllama-1.1b.gguf"),
    false,
  );
  assert.equal(
    draftCompatible("/models/Meta-Llama-3.1-8B.gguf", "/models/Meta-Llama-3.2-1B.gguf"),
    true,
  );
  assert.equal(
    draftCompatible("/m/Mistral-7B-Instruct.gguf", "/m/Mistral-7B-draft.gguf"),
    true,
  );
  assert.equal(
    draftCompatible("/m/gemma-2-9b.gguf", "/m/gemma-2-2b.gguf"),
    true,
  );
});

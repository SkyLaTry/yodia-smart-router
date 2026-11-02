import assert from "node:assert/strict";
import { test } from "node:test";
import {
  applyExactPathThinkingKwargs,
  coalesceReasoningContent,
  normalizeChatCompletionJson,
  normalizeSseDataPayload,
  sanitizeRoleLeak,
  stripRoleTokens,
} from "./forward.js";

test("coalesceReasoningContent fills empty content", () => {
  const msg: Record<string, unknown> = {
    content: "",
    reasoning_content: "Hello there.",
  };
  coalesceReasoningContent(msg);
  assert.equal(msg.content, "Hello there.");
});

test("coalesceReasoningContent does not merge reasoning into stream deltas", () => {
  const delta: Record<string, unknown> = {
    content: "",
    reasoning_content: "thinking…",
  };
  coalesceReasoningContent(delta, true);
  assert.equal(delta.content, "");
  assert.equal(delta.reasoning_content, "thinking…");
});

test("sanitizeRoleLeak drops role-only assistant marker", () => {
  assert.equal(sanitizeRoleLeak("<|assistant|>"), "");
  assert.equal(sanitizeRoleLeak("Hi <|assistant|> there"), "Hi there");
});

test("stripRoleTokens keeps leading spaces for stream deltas", () => {
  assert.equal(stripRoleTokens(" are"), " are");
  assert.equal(stripRoleTokens(" "), " ");
});

test("coalesceReasoningContent preserves stream delta spaces", () => {
  const delta: Record<string, unknown> = { content: " are" };
  coalesceReasoningContent(delta, true);
  assert.equal(delta.content, " are");
});

test("normalizeSseDataPayload preserves spaced stream chunks", () => {
  const raw = JSON.stringify({
    choices: [{ delta: { content: " world" } }],
  });
  const out = JSON.parse(normalizeSseDataPayload(raw)) as {
    choices: Array<{ delta: { content: string } }>;
  };
  assert.equal(out.choices[0]!.delta.content, " world");
});

test("coalesceReasoningContent replaces role-only content", () => {
  const msg: Record<string, unknown> = {
    content: "<|assistant|>",
    reasoning_content: "Hello there.",
  };
  coalesceReasoningContent(msg);
  assert.equal(msg.content, "Hello there.");
});

test("normalizeChatCompletionJson maps reasoning", () => {
  const raw = JSON.stringify({
    choices: [
      { message: { role: "assistant", content: "", reasoning_content: "OK" } },
    ],
  });
  const out = JSON.parse(normalizeChatCompletionJson(raw)) as {
    choices: Array<{ message: { content: string } }>;
  };
  assert.equal(out.choices[0]!.message.content, "OK");
});

test("applyExactPathThinkingKwargs forces off for non-reasoning GGUFs", () => {
  const prevEnable = process.env.YSR_ENABLE_THINKING;
  const prevDisable = process.env.YSR_DISABLE_THINKING;
  delete process.env.YSR_ENABLE_THINKING;
  delete process.env.YSR_DISABLE_THINKING;
  try {
    const payload: Record<string, unknown> = {};
    applyExactPathThinkingKwargs(payload, { reasoning: false });
    assert.deepEqual(payload.chat_template_kwargs, { enable_thinking: false });
  } finally {
    if (prevEnable !== undefined) process.env.YSR_ENABLE_THINKING = prevEnable;
    else delete process.env.YSR_ENABLE_THINKING;
    if (prevDisable !== undefined) process.env.YSR_DISABLE_THINKING = prevDisable;
    else delete process.env.YSR_DISABLE_THINKING;
  }
});

test("applyExactPathThinkingKwargs preserves thinking for reasoning GGUFs", () => {
  const prevEnable = process.env.YSR_ENABLE_THINKING;
  const prevDisable = process.env.YSR_DISABLE_THINKING;
  delete process.env.YSR_ENABLE_THINKING;
  delete process.env.YSR_DISABLE_THINKING;
  try {
    const payload: Record<string, unknown> = {
      chat_template_kwargs: { enable_thinking: true },
    };
    applyExactPathThinkingKwargs(payload, { reasoning: true });
    assert.deepEqual(payload.chat_template_kwargs, {
      enable_thinking: true,
      preserve_thinking: true,
    });
    const bare: Record<string, unknown> = {};
    applyExactPathThinkingKwargs(bare, { reasoning: true });
    assert.deepEqual(bare.chat_template_kwargs, { preserve_thinking: true });
    assert.equal(
      (bare.chat_template_kwargs as { enable_thinking?: boolean }).enable_thinking,
      undefined,
    );
  } finally {
    if (prevEnable !== undefined) process.env.YSR_ENABLE_THINKING = prevEnable;
    else delete process.env.YSR_ENABLE_THINKING;
    if (prevDisable !== undefined) process.env.YSR_DISABLE_THINKING = prevDisable;
    else delete process.env.YSR_DISABLE_THINKING;
  }
});

import assert from "node:assert/strict";
import test from "node:test";
import {
  parseGlm47ToolCallsFromContent,
  peelThinkFromContent,
  salvageGlm47StyleMessage,
} from "./glm47Salvage.js";
import {
  isOpenRouterBaseUrl,
  openRouterAttributionHeaders,
  pickPassthroughUpstreamHeaders,
} from "./forward.js";

test("parseGlm47ToolCallsFromContent: single call with JSON arg", () => {
  const content =
    `Sure.\n<tool_call>read_file` +
    `<arg_key>filePath</arg_key><arg_value>"/tmp/a.ts"</arg_value>` +
    `</tool_call>`;
  const calls = parseGlm47ToolCallsFromContent(content);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].function.name, "read_file");
  assert.deepEqual(JSON.parse(calls[0].function.arguments), {
    filePath: "/tmp/a.ts",
  });
});

test("parseGlm47ToolCallsFromContent: multi call + plain string arg", () => {
  const content =
    `<tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>` +
    `<tool_call>get_weather<arg_key>location</arg_key><arg_value>Tokyo</arg_value></tool_call>`;
  const calls = parseGlm47ToolCallsFromContent(content);
  assert.equal(calls.length, 2);
  assert.equal(JSON.parse(calls[0].function.arguments).location, "Paris");
  assert.equal(JSON.parse(calls[1].function.arguments).location, "Tokyo");
});

test("peelThinkFromContent", () => {
  const { content, reasoning } = peelThinkFromContent(
    `<think>plan steps</think>\nHello`,
  );
  assert.equal(reasoning, "plan steps");
  assert.match(content, /Hello/);
  assert.doesNotMatch(content, /<think>/);
});

test("salvageGlm47StyleMessage: tools + think on final message", () => {
  const msg: Record<string, unknown> = {
    role: "assistant",
    content:
      `<think>need file</think>` +
      `<tool_call>read_file<arg_key>filePath</arg_key><arg_value>"x.ts"</arg_value></tool_call>`,
  };
  salvageGlm47StyleMessage(msg);
  assert.ok(Array.isArray(msg.tool_calls));
  assert.equal((msg.tool_calls as { function: { name: string } }[])[0].function.name, "read_file");
  assert.equal(msg.reasoning_content, "need file");
  assert.equal(String(msg.content || "").includes("<tool_call>"), false);
});

test("salvageGlm47StyleMessage: streaming does not invent tool_calls", () => {
  const msg: Record<string, unknown> = {
    content: `<tool_call>read_file<arg_key>filePath</arg_key><arg_value>"x.ts"</arg_value></tool_call>`,
  };
  salvageGlm47StyleMessage(msg, { streaming: true });
  assert.equal(msg.tool_calls, undefined);
});

test("isOpenRouterBaseUrl", () => {
  assert.equal(isOpenRouterBaseUrl("https://openrouter.ai/api/v1"), true);
  assert.equal(isOpenRouterBaseUrl("https://api.openai.com/v1"), false);
});

test("openRouterAttributionHeaders defaults + override", () => {
  const prevR = process.env.YSR_ONLINE_HTTP_REFERER;
  const prevT = process.env.YSR_ONLINE_APP_TITLE;
  delete process.env.YSR_ONLINE_HTTP_REFERER;
  delete process.env.YSR_ONLINE_APP_TITLE;
  const d = openRouterAttributionHeaders();
  assert.equal(d["HTTP-Referer"], "https://yodia.ai");
  assert.equal(d["X-OpenRouter-Title"], "Yodia Smart Router");
  process.env.YSR_ONLINE_HTTP_REFERER = "https://example.test";
  process.env.YSR_ONLINE_APP_TITLE = "TestApp";
  const o = openRouterAttributionHeaders();
  assert.equal(o["HTTP-Referer"], "https://example.test");
  assert.equal(o["X-OpenRouter-Title"], "TestApp");
  if (prevR === undefined) delete process.env.YSR_ONLINE_HTTP_REFERER;
  else process.env.YSR_ONLINE_HTTP_REFERER = prevR;
  if (prevT === undefined) delete process.env.YSR_ONLINE_APP_TITLE;
  else process.env.YSR_ONLINE_APP_TITLE = prevT;
});

test("pickPassthroughUpstreamHeaders", () => {
  const h = new Headers({
    "x-generation-id": "gen-abc",
    "x-ratelimit-remaining": "9",
    "content-type": "application/json",
  });
  const picked = pickPassthroughUpstreamHeaders(h);
  assert.equal(picked["x-generation-id"], "gen-abc");
  assert.equal(picked["x-ratelimit-remaining"], "9");
  assert.equal(picked["content-type"], undefined);
});

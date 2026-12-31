import assert from "node:assert/strict";
import { test } from "node:test";
import {
  classifyAutoIntent,
  requestHasVisionParts,
  requestWantsTools,
} from "./autoIntent.js";

test("classifyAutoIntent: coding from fence + keywords", () => {
  const r = classifyAutoIntent({
    messages: [
      {
        role: "user",
        content: "Please implement a fix:\n```ts\nexport function foo() {}\n```",
      },
    ],
  });
  assert.equal(r.intent, "coding");
  assert.ok(r.reasons.includes("code_fence"));
});

test("classifyAutoIntent: roleplay keywords", () => {
  const r = classifyAutoIntent({
    messages: [
      {
        role: "user",
        content: "OOC: stay in character for this roleplay scene:",
      },
    ],
  });
  assert.equal(r.intent, "roleplay");
  assert.ok(r.reasons.includes("roleplay_keywords"));
});

test("classifyAutoIntent: vision wins over text", () => {
  const r = classifyAutoIntent({
    messages: [
      {
        role: "user",
        content: [
          { type: "text", text: "implement a bugfix" },
          { type: "image_url", image_url: { url: "data:image/png;base64,xx" } },
        ],
      },
    ],
  });
  assert.equal(r.intent, "vision");
  assert.ok(requestHasVisionParts({
    messages: [
      {
        role: "user",
        content: [{ type: "image_url", image_url: { url: "x" } }],
      },
    ],
  }));
});

test("classifyAutoIntent: tools payload", () => {
  const body = {
    messages: [{ role: "user", content: "what's the weather" }],
    tools: [{ type: "function", function: { name: "get_weather" } }],
  };
  assert.equal(requestWantsTools(body), true);
  const r = classifyAutoIntent(body);
  assert.equal(r.intent, "tools");
});

test("classifyAutoIntent: default general", () => {
  const r = classifyAutoIntent({
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(r.intent, "general");
});

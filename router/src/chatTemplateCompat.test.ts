import assert from "node:assert/strict";
import test from "node:test";
import {
  chatTemplateNeedsJinjaHexEscapes,
  sanitizeJinjaHexEscapes,
} from "./chatTemplateCompat.js";

test("detects Flint-style \\x00 null strip in chat template", () => {
  const tpl =
    '{{- t | replace("\\x00", "") | replace("\\n", " ") -}}';
  assert.equal(chatTemplateNeedsJinjaHexEscapes(tpl), true);
});

test("sanitize drops null-strip filter and expands other hex escapes", () => {
  const tpl =
    '{{- t | replace("\\x00", "") | replace("\\x41", "A") }} {{ "\\x42" }}';
  const out = sanitizeJinjaHexEscapes(tpl);
  assert.equal(chatTemplateNeedsJinjaHexEscapes(out), false);
  assert.ok(!out.includes("\\x00"));
  assert.ok(out.includes("B") || out.includes('"B"'));
});

test("plain templates pass through", () => {
  const tpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
  assert.equal(chatTemplateNeedsJinjaHexEscapes(tpl), false);
  assert.equal(sanitizeJinjaHexEscapes(tpl), tpl);
});

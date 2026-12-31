import assert from "node:assert/strict";
import test from "node:test";
import { ggufLooksGlm47StyleTools, ggufLooksReasoning } from "./gguf.js";

const FLINT_TPL = `<|system|>
# Tools
<tools>
{{ fn | tojson }}
</tools>
For each function call, output:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value></tool_call>
{% endif %}
{%- elif m.role == 'tool' -%}
<|observation|><tool_response>{{ content }}</tool_response>
{%- endif -%}
`;

test("ggufLooksGlm47StyleTools: Flint-like template", () => {
  assert.equal(
    ggufLooksGlm47StyleTools({ chatTemplate: FLINT_TPL }),
    true,
  );
});

test("ggufLooksGlm47StyleTools: architecture flint alone", () => {
  assert.equal(
    ggufLooksGlm47StyleTools({
      chatTemplate: "plain",
      architecture: "flint",
    }),
    true,
  );
});

test("ggufLooksGlm47StyleTools: path stem flint", () => {
  assert.equal(
    ggufLooksGlm47StyleTools({
      chatTemplate: "",
      path: "/models/flint-UD-Q4_K_XL.gguf",
    }),
    true,
  );
});

test("ggufLooksGlm47StyleTools: Qwen think template is not glm47 tools", () => {
  assert.equal(
    ggufLooksGlm47StyleTools({
      chatTemplate: "{% if enable_thinking %}<think>{% endif %}",
    }),
    false,
  );
  assert.equal(
    ggufLooksReasoning({
      chatTemplate: "{% if enable_thinking %}<think>{% endif %}",
    }),
    true,
  );
});

test("ggufLooksGlm47StyleTools: plain chat is false", () => {
  assert.equal(
    ggufLooksGlm47StyleTools({ chatTemplate: "plain {{ messages }}" }),
    false,
  );
});

test("ggufLooksGlm47StyleTools: incomplete tool markers false", () => {
  assert.equal(
    ggufLooksGlm47StyleTools({
      chatTemplate: "<tool_call>name</tool_call> no arg_key",
    }),
    false,
  );
});

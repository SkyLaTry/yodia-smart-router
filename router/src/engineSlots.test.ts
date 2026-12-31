import assert from "node:assert/strict";
import test from "node:test";
import { slotFilename } from "./engineSlots.js";

test("slotFilename sanitizes session and fingerprint", () => {
  const name = slotFilename("chat/abc:123", "Bonsai.gguf_c65536_r0_fa1_ngl99");
  assert.ok(name.endsWith(".bin"));
  assert.equal(name.includes("/"), false);
  assert.equal(name.includes(":"), false);
  assert.ok(name.includes("__"));
});

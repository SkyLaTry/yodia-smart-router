import assert from "node:assert/strict";
import { test } from "node:test";
import { adaptiveNgramWidth } from "./engineLaunch.js";

test("adaptive ngram width grows on high acceptance", () => {
  assert.equal(adaptiveNgramWidth(6, 0.95), 8);
});

test("adaptive ngram width shrinks on collapse", () => {
  assert.equal(adaptiveNgramWidth(8, 0.32), 6);
  assert.equal(adaptiveNgramWidth(6, 0.32), 4);
});

test("adaptive ngram width holds inside the band and clamps", () => {
  assert.equal(adaptiveNgramWidth(6, 0.7), 6);
  assert.equal(adaptiveNgramWidth(4, 0.1), 4);
  assert.equal(adaptiveNgramWidth(8, 0.99), 8);
});

test("missing acceptance keeps the previous width", () => {
  assert.equal(adaptiveNgramWidth(6, null), 6);
  assert.equal(adaptiveNgramWidth(Number.NaN, null), 6);
});

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  specMetricsFromTimings,
  shouldKeepSpeculative,
} from "./specMetrics.js";

test("specMetricsFromTimings parses draft accept ratio", () => {
  const m = specMetricsFromTimings({
    draft_n: 100,
    draft_n_accepted: 40,
    predicted_n: 50,
  });
  assert.ok(m);
  assert.equal(m!.acceptRatio, 0.4);
  assert.ok(m!.acceptedPerStep > 1);
  assert.equal(m!.effective, true);
});

test("shouldKeepSpeculative allows warmup samples", () => {
  assert.equal(
    shouldKeepSpeculative({ draftTokens: 10, acceptRatio: 0, acceptedPerStep: 1, acceptedTokens: 0, effective: false }),
    true,
  );
});

test("shouldKeepSpeculative rejects useless speculation", () => {
  assert.equal(
    shouldKeepSpeculative({
      draftTokens: 200,
      acceptedTokens: 5,
      acceptRatio: 0.025,
      acceptedPerStep: 1.02,
      effective: false,
    }),
    false,
  );
});

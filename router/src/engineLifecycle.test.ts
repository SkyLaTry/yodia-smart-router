import assert from "node:assert/strict";
import { test } from "node:test";
import {
  beginEngineRequest,
  DEFAULT_IDLE_UNLOAD_SEC,
  endEngineRequest,
  engineRequestCount,
  getIdleUnloadSec,
  idleMsRemaining,
  touchEngineActivity,
} from "./engineLifecycle.js";

test("getIdleUnloadSec defaults to 10 minutes", () => {
  const prev = process.env.YSR_IDLE_UNLOAD_SEC;
  delete process.env.YSR_IDLE_UNLOAD_SEC;
  try {
    assert.equal(getIdleUnloadSec(), DEFAULT_IDLE_UNLOAD_SEC);
    assert.equal(getIdleUnloadSec(), 600);
  } finally {
    if (prev === undefined) delete process.env.YSR_IDLE_UNLOAD_SEC;
    else process.env.YSR_IDLE_UNLOAD_SEC = prev;
  }
});

test("touchEngineActivity enables idle countdown", () => {
  touchEngineActivity();
  const left = idleMsRemaining();
  assert.ok(
    left !== null && left > 0 && left <= DEFAULT_IDLE_UNLOAD_SEC * 1000,
  );
});

test("in-flight requests block unload eligibility", () => {
  touchEngineActivity();
  beginEngineRequest();
  try {
    assert.equal(engineRequestCount(), 1);
  } finally {
    endEngineRequest();
    assert.equal(engineRequestCount(), 0);
  }
});

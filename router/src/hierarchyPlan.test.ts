import assert from "node:assert/strict";
import { test } from "node:test";
import { planHierarchyTiers } from "./hierarchyPlan.js";

test("hierarchy packs GPU then RAM then DISK by bytes", () => {
  const p = planHierarchyTiers({
    weightBytes: 40 * 1024 ** 3,
    vramBytes: 8 * 1024 ** 3,
    ramBytes: 16 * 1024 ** 3,
    diskBytes: 500 * 1024 ** 3,
    nLayers: 80,
  });
  assert.ok(p.layersGpu > 0);
  assert.ok(p.layersGpu < 80);
  assert.ok(p.layersDisk > 0 || p.layersRam > 0);
  assert.equal(p.fitless, true);
  assert.equal(p.ok, true);
  assert.equal(p.layersGpu + p.layersRam + p.layersDisk, 80);
});

test("hierarchy refuses fitless without disk", () => {
  const p = planHierarchyTiers({
    weightBytes: 100 * 1024 ** 3,
    vramBytes: 8 * 1024 ** 3,
    ramBytes: 16 * 1024 ** 3,
    diskBytes: 0,
    nLayers: 100,
  });
  assert.equal(p.ok, false);
  assert.ok(p.refuseReason);
});

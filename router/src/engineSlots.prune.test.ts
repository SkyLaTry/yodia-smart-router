import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import {
  pruneSlotDiskBudget,
  slotDiskBudgetBytes,
  SLOT_DISK_TARGET_BYTES,
  SLOT_DISK_TRIGGER_BYTES,
} from "./engineSlots.js";

const prevBudget = process.env.YSR_SLOT_DISK_BUDGET_GB;
const prevTarget = process.env.YSR_SLOT_DISK_TARGET_GB;

after(() => {
  if (prevBudget === undefined) delete process.env.YSR_SLOT_DISK_BUDGET_GB;
  else process.env.YSR_SLOT_DISK_BUDGET_GB = prevBudget;
  if (prevTarget === undefined) delete process.env.YSR_SLOT_DISK_TARGET_GB;
  else process.env.YSR_SLOT_DISK_TARGET_GB = prevTarget;
});

function writeBin(dir: string, name: string, bytes: number, mtimeMs: number): void {
  const fp = path.join(dir, name);
  fs.writeFileSync(fp, Buffer.alloc(bytes));
  fs.utimesSync(fp, new Date(mtimeMs / 1000), new Date(mtimeMs / 1000));
}

test("defaults are 8 GiB trigger and 7 GiB target", () => {
  delete process.env.YSR_SLOT_DISK_BUDGET_GB;
  delete process.env.YSR_SLOT_DISK_TARGET_GB;
  assert.equal(SLOT_DISK_TRIGGER_BYTES, 8 * 1024 ** 3);
  assert.equal(SLOT_DISK_TARGET_BYTES, 7 * 1024 ** 3);
  const b = slotDiskBudgetBytes();
  assert.equal(b.trigger, SLOT_DISK_TRIGGER_BYTES);
  assert.equal(b.target, SLOT_DISK_TARGET_BYTES);
});

test("under trigger: no prune", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-slots-"));
  try {
    const trigger = 1000;
    const target = 700;
    writeBin(dir, "a.bin", 400, 1_000);
    writeBin(dir, "b.bin", 400, 2_000);
    const r = pruneSlotDiskBudget(dir, { trigger, target });
    assert.equal(r.removed, 0);
    assert.equal(r.totalAfter, 800);
    assert.ok(fs.existsSync(path.join(dir, "a.bin")));
    assert.ok(fs.existsSync(path.join(dir, "b.bin")));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("over 8-class trigger: delete oldest until ≤7-class target (not lower)", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-slots-"));
  try {
    // Scale: trigger 1000, target 700 — same ratio as 8→7 GiB.
    const trigger = 1000;
    const target = 700;
    writeBin(dir, "old.bin", 400, 1_000);
    writeBin(dir, "mid.bin", 400, 2_000);
    writeBin(dir, "new.bin", 400, 3_000); // total 1200 > 1000
    const r = pruneSlotDiskBudget(dir, { trigger, target });
    // 1200 → drop old (800) still > 700 → drop mid (400) ≤ 700 → stop.
    assert.equal(r.removed, 2);
    assert.equal(r.totalAfter, 400);
    assert.equal(fs.existsSync(path.join(dir, "old.bin")), false);
    assert.equal(fs.existsSync(path.join(dir, "mid.bin")), false);
    assert.ok(fs.existsSync(path.join(dir, "new.bin")));
    // Must not delete the last file once already ≤ target.
    assert.ok(r.totalAfter <= target);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("stops at target even when more old files exist", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-slots-"));
  try {
    const trigger = 1000;
    const target = 700;
    writeBin(dir, "a.bin", 250, 1_000);
    writeBin(dir, "b.bin", 250, 2_000);
    writeBin(dir, "c.bin", 250, 3_000);
    writeBin(dir, "d.bin", 250, 4_000);
    writeBin(dir, "e.bin", 250, 5_000); // 1250
    const r = pruneSlotDiskBudget(dir, { trigger, target });
    // 1250 → drop a (1000) still > 700 → drop b (750) still > 700 → drop c (500) ≤ 700.
    assert.equal(r.removed, 3);
    assert.equal(r.totalAfter, 500);
    assert.ok(fs.existsSync(path.join(dir, "d.bin")));
    assert.ok(fs.existsSync(path.join(dir, "e.bin")));
    assert.equal(fs.existsSync(path.join(dir, "a.bin")), false);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("ignores non-.bin files", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-slots-"));
  try {
    writeBin(dir, "keep.bin", 600, 1_000);
    fs.writeFileSync(path.join(dir, "notes.txt"), Buffer.alloc(600));
    const r = pruneSlotDiskBudget(dir, { trigger: 500, target: 100 });
    assert.equal(r.removed, 1);
    assert.ok(fs.existsSync(path.join(dir, "notes.txt")));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

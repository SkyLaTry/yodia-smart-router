import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import {
  calibrateDisk,
  calibrationPath,
  classifyDiskSamples,
  deriveGpuBandwidthGiBs,
  measureDiskBandwidth,
  readHostCalibration,
  recordDecodeBandwidth,
  writeHostCalibration,
} from "./hostCalibration.js";

const GIB = 1024 ** 3;

/** Run `fn` against a throwaway YSR_HOME so tests never touch a real one. */
function withHome(fn: (home: string) => void): void {
  const prior = process.env.YSR_HOME;
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-cal-"));
  process.env.YSR_HOME = home;
  try {
    fn(home);
  } finally {
    if (prior === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prior;
    fs.rmSync(home, { recursive: true, force: true });
  }
}

test("device bandwidth inverts T = T_fix + bytes / BW", () => {
  /* 20 GiB of weights at 800 GiB/s = 25 ms, plus 10 ms of fixed graph cost. */
  const giBs = deriveGpuBandwidthGiBs({
    activeWeightBytes: 20 * GIB,
    secondsPerToken: 0.025 + 0.01,
    fixedSeconds: 0.01,
  });
  assert.ok(giBs !== null);
  assert.ok(Math.abs(giBs - 800) < 1);
});

test("an observation the fixed cost already explains constrains nothing", () => {
  assert.equal(
    deriveGpuBandwidthGiBs({
      activeWeightBytes: 20 * GIB,
      secondsPerToken: 0.01,
      fixedSeconds: 0.0104,
    }),
    null,
  );
});

test("implausible derived bandwidth is rejected rather than stored", () => {
  assert.equal(
    deriveGpuBandwidthGiBs({
      activeWeightBytes: 1024,
      secondsPerToken: 0.02,
      fixedSeconds: 0.01,
    }),
    null,
  );
});

test("calibration round-trips and merges patches", () => {
  withHome(() => {
    writeHostCalibration({ gpuName: "RTX 3090", gpuGiBs: 780 });
    writeHostCalibration({ diskGiBs: 6.2 });
    const cal = readHostCalibration();
    assert.equal(cal?.gpuGiBs, 780);
    assert.equal(cal?.diskGiBs, 6.2);
  });
});

test("a device number does not survive a change of GPU", () => {
  withHome(() => {
    writeHostCalibration({ gpuName: "RTX 3090", gpuGiBs: 780 });
    writeHostCalibration({ gpuName: "RTX 4090", gpuGiBs: 840 });
    const cal = readHostCalibration();
    assert.equal(cal?.gpuName, "RTX 4090");
    assert.equal(cal?.gpuGiBs, 840);
  });
});

test("a calibration from an older methodology is ignored", () => {
  withHome((home) => {
    fs.mkdirSync(home, { recursive: true });
    fs.writeFileSync(
      calibrationPath(),
      JSON.stringify({ version: 0, measuredAt: new Date().toISOString(), gpuGiBs: 1 }),
    );
    assert.equal(readHostCalibration(), null);
  });
});

test("a stale calibration is ignored", () => {
  withHome((home) => {
    fs.mkdirSync(home, { recursive: true });
    fs.writeFileSync(
      calibrationPath(),
      JSON.stringify({
        version: 1,
        measuredAt: new Date(Date.now() - 90 * 864e5).toISOString(),
        gpuGiBs: 1,
      }),
    );
    assert.equal(readHostCalibration(), null);
  });
});

test("a usable decode observation is recorded", () => {
  withHome(() => {
    const giBs = recordDecodeBandwidth({
      gpuName: "RTX 3090",
      activeWeightBytes: 20 * GIB,
      secondsPerToken: 0.035,
      fixedSeconds: 0.01,
    });
    assert.ok(giBs !== null);
    assert.ok(Math.abs(readHostCalibration()!.gpuGiBs! - 800) < 1);
  });
});

test("an unusable observation stores nothing", () => {
  withHome(() => {
    assert.equal(
      recordDecodeBandwidth({
        activeWeightBytes: 20 * GIB,
        secondsPerToken: 0.005,
        fixedSeconds: 0.01,
      }),
      null,
    );
    assert.equal(readHostCalibration()?.gpuGiBs, undefined);
  });
});

test("a wide spread of read rates means real storage was seen", () => {
  /* Measured on btrfs: page-cached regions ~9-10 GiB/s, uncached ~1.3. */
  const v = classifyDiskSamples([9.8, 1.3, 9.1, 6.4, 1.4]);
  assert.equal(v?.cold, true);
  assert.equal(v?.giBs, 1.3);
});

test("a tight cluster of read rates means every region was cached", () => {
  const v = classifyDiskSamples([5.27, 5.35, 5.62, 5.99, 6.41, 6.74]);
  assert.equal(v?.cold, false);
});

test("the reported disk rate is the slowest sample, not the mean", () => {
  assert.equal(classifyDiskSamples([8, 2, 6])?.giBs, 2);
});

test("non-finite samples yield no verdict", () => {
  assert.equal(classifyDiskSamples([Number.NaN, 0, -1]), null);
});

test("a file too small to time is not measured", () => {
  withHome((home) => {
    const f = path.join(home, "tiny.bin");
    fs.writeFileSync(f, Buffer.alloc(1024));
    assert.equal(measureDiskBandwidth(f), null);
  });
});

test("a missing file is not measured", () => {
  withHome((home) => {
    assert.equal(measureDiskBandwidth(path.join(home, "nope.bin")), null);
  });
});

test("a real file is sampled across several regions", () => {
  withHome((home) => {
    const f = path.join(home, "probe.bin");
    fs.writeFileSync(f, Buffer.alloc(96 * 1024 * 1024, 7));
    const probe = measureDiskBandwidth(f, { totalBytes: 64 * 1024 * 1024 });
    assert.ok(probe !== null);
    assert.ok(probe.giBs > 0);
    assert.ok(probe.samplesGiBs.length > 1);
    assert.equal(probe.giBs, probe.samplesGiBs[0]);
  });
});

test("only a cold measurement becomes the disk tier", () => {
  withHome((home) => {
    const f = path.join(home, "warm.bin");
    fs.writeFileSync(f, Buffer.alloc(96 * 1024 * 1024, 7));
    const probe = calibrateDisk(f);
    assert.ok(probe !== null);
    /* A cached probe describes RAM and must never be stored as storage. */
    if (probe.cold) {
      assert.equal(readHostCalibration()?.diskGiBs, probe.giBs);
    } else {
      assert.equal(readHostCalibration()?.diskGiBs, undefined);
    }
  });
});

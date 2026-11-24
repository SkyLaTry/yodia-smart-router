import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, after } from "node:test";
import { cudaVendorLibDirs } from "./engineLaunch.js";
import {
  healStaleYsrCtxCap,
  isManagedEngineBinary,
  isReleaseEngineBinary,
  loadYsrRouterEnv,
  probeLlamaBinaryAccel,
  ysrHome,
} from "./paths.js";

/** Isolate from the user's LMS-symlinked ~/.yodia-smart-router/bin. */
const fixtureHome = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-paths-"));
const prevYsrHome = process.env.YSR_HOME;
process.env.YSR_HOME = fixtureHome;
fs.mkdirSync(path.join(fixtureHome, "bin"), { recursive: true });
const managedBin = path.join(fixtureHome, "bin", "llama-server");
fs.writeFileSync(managedBin, "#!/bin/sh\necho mock\n", { mode: 0o755 });

after(() => {
  if (prevYsrHome === undefined) delete process.env.YSR_HOME;
  else process.env.YSR_HOME = prevYsrHome;
  fs.rmSync(fixtureHome, { recursive: true, force: true });
});

test("binaries under $YSR_HOME/bin count as our managed engine", () => {
  assert.equal(ysrHome(), fixtureHome);
  assert.equal(isManagedEngineBinary(managedBin), true);
});

test("borrowed app backends are not managed", () => {
  const lms = path.join(
    os.homedir(),
    ".lmstudio",
    "extensions",
    "backends",
    "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.28.2",
    "llama-server",
  );
  assert.equal(isManagedEngineBinary(lms), false);
});

test("LMS symlink under bin is not managed (peer CUDA)", () => {
  const linkHome = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-link-"));
  const prev = process.env.YSR_HOME;
  process.env.YSR_HOME = linkHome;
  try {
    const binDir = path.join(linkHome, "bin");
    fs.mkdirSync(binDir, { recursive: true });
    const target = path.join(os.tmpdir(), "fake-lms-llama-server");
    fs.writeFileSync(target, "x", { mode: 0o755 });
    const link = path.join(binDir, "llama-server");
    fs.symlinkSync(target, link);
    assert.equal(isManagedEngineBinary(link), false);
  } finally {
    if (prev === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prev;
    fs.rmSync(linkHome, { recursive: true, force: true });
  }
});

test("the managed bin directory itself is not a binary in it", () => {
  assert.equal(isManagedEngineBinary(path.join(ysrHome(), "bin")), false);
});

test("a sibling directory sharing the prefix is not managed", () => {
  assert.equal(isManagedEngineBinary(`${ysrHome()}/binaries/x`), false);
});

test("our engine borrows no library path from other apps", () => {
  const dirs = cudaVendorLibDirs(managedBin);
  assert.deepEqual(dirs, [path.join(ysrHome(), "bin")]);
  assert.equal(
    dirs.some((d) => /lmstudio|ollama/i.test(d)),
    false,
  );
});

test("borrowed backends keep their own vendored runtime", () => {
  const lms = path.join(
    os.homedir(),
    ".lmstudio",
    "extensions",
    "backends",
    "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.28.2",
    "llama-server",
  );
  const dirs = cudaVendorLibDirs(lms);
  assert.equal(dirs[0], path.dirname(lms));
});

test("healStaleYsrCtxCap drops sub-floor YSR_CTX_CAP from env + router.env", () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-ctxcap-"));
  const envFile = path.join(home, "router.env");
  fs.writeFileSync(
    envFile,
    "YSR_VISION=0\nYSR_CTX_CAP=8192\nYSR_MTP=0\n",
    "utf8",
  );
  const env: NodeJS.ProcessEnv = { YSR_CTX_CAP: "8192" };
  assert.equal(healStaleYsrCtxCap({ env, routerEnvPath: envFile }), true);
  assert.equal(env.YSR_CTX_CAP, undefined);
  const healed = fs.readFileSync(envFile, "utf8");
  assert.match(healed, /# YSR_CTX_CAP=8192/);
  assert.doesNotMatch(healed, /^YSR_CTX_CAP=8192$/m);
  fs.rmSync(home, { recursive: true, force: true });
});

test("probeLlamaBinaryAccel follows symlink into engine/release cuda pack", () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-accel-"));
  const prev = process.env.YSR_HOME;
  process.env.YSR_HOME = home;
  try {
    const release = path.join(home, "engine", "release");
    const binDir = path.join(home, "bin");
    fs.mkdirSync(release, { recursive: true });
    fs.mkdirSync(binDir, { recursive: true });
    const realBin = path.join(release, "llama-server");
    fs.writeFileSync(realBin, "x", { mode: 0o755 });
    fs.writeFileSync(path.join(release, "libggml-cuda.so"), "x");
    fs.writeFileSync(path.join(release, "libcudart.so.13"), "x");
    const link = path.join(binDir, "llama-server");
    fs.symlinkSync(realBin, link);
    assert.equal(probeLlamaBinaryAccel(link), "cuda");
    assert.equal(isReleaseEngineBinary(link), true);
    assert.equal(isReleaseEngineBinary(realBin), true);
  } finally {
    if (prev === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prev;
    fs.rmSync(home, { recursive: true, force: true });
  }
});

test("loadYsrRouterEnv never applies sub-floor YSR_CTX_CAP", () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-loadenv-"));
  const prevHome = process.env.YSR_HOME;
  const prevCap = process.env.YSR_CTX_CAP;
  process.env.YSR_HOME = home;
  delete process.env.YSR_CTX_CAP;
  try {
    fs.mkdirSync(home, { recursive: true });
    fs.writeFileSync(
      path.join(home, "router.env"),
      "YSR_CTX_CAP=8192\nYSR_VISION=0\n",
      "utf8",
    );
    loadYsrRouterEnv();
    assert.equal(process.env.YSR_CTX_CAP, undefined);
    assert.equal(process.env.YSR_VISION, "0");
  } finally {
    if (prevHome === undefined) delete process.env.YSR_HOME;
    else process.env.YSR_HOME = prevHome;
    if (prevCap === undefined) delete process.env.YSR_CTX_CAP;
    else process.env.YSR_CTX_CAP = prevCap;
    fs.rmSync(home, { recursive: true, force: true });
  }
});

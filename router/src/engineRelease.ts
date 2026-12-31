/**
 * Download / refresh ExactPath llama-server from the YSR engine Release CDN.
 *
 * Channel (first match):
 *   YSR_ENGINE_RELEASE / VITE_YODIA_SMART_ROUTER_ENGINE_RELEASE / YODIA_SMART_ROUTER_ENGINE_RELEASE
 *   else default GitHub latest/download base (disable with YSR_ENGINE_RELEASE=0).
 *
 * Assets: ysr-engine-{linux|win}-x64-{cuda|vulkan|cpu}.tar.gz (+ optional .sha256)
 * Install: ~/.yodia-smart-router/engine/release/ + symlink bin/llama-server
 * Accel: nvidia-smi → cuda, else vulkan (linux/win), else cpu.
 *
 * Private GitHub Releases 404 on browser URLs; fetchBytes falls back to the
 * Releases API + GITHUB_TOKEN / GH_TOKEN / YODIA_GITHUB_TOKEN / `gh auth token`.
 *
 * Auto-heal: on unknown-architecture / too-old binary, ensureEngineModel may call
 * ensureEngineFromRelease({ force: true }) once when YSR_ENGINE_AUTO_UPDATE≠0.
 */

import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { ysrHome } from "./paths.js";

const STAMP = "engine-release.json";
const DEFAULT_BASE =
  "https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download";

/** Arches that need a minimum ggml build number (from `llama-server --version`). */
export const ARCH_MIN_LLAMA_BUILD: Record<string, number> = {
  inkling2_loop: 12600,
  inkling2: 12600,
  /** Current Heretic / stock qwen3.5 GGUFs need the same modern ExactPath pack. */
  qwen35: 12600,
  qwen3: 12600,
};

export type EngineReleaseStamp = {
  asset_url: string;
  sha256?: string | null;
  accel: string;
  llama_tag?: string | null;
  installed_at_unix: number;
};

function placeholder(url: string): boolean {
  return (
    !url ||
    /YOUR_GITHUB_USER|REPLACE_ME/i.test(url) ||
    !/^https?:\/\//i.test(url)
  );
}

/** Resolved CDN base, or null when auto-update is disabled / unconfigured. */
export function engineReleaseBaseUrl(): string | null {
  const raw = (
    process.env.YSR_ENGINE_RELEASE ||
    process.env.YODIA_SMART_ROUTER_ENGINE_RELEASE ||
    process.env.VITE_YODIA_SMART_ROUTER_ENGINE_RELEASE ||
    ""
  ).trim();
  if (raw === "0" || raw.toLowerCase() === "off" || raw.toLowerCase() === "false") {
    return null;
  }
  if (raw && !placeholder(raw)) return raw.replace(/\/+$/, "");
  // Default on: public YSR Release channel (token may be needed while private).
  if (process.env.YSR_ENGINE_RELEASE_DEFAULT === "0") return null;
  return DEFAULT_BASE;
}

export function engineAutoUpdateEnabled(): boolean {
  const flag = (process.env.YSR_ENGINE_AUTO_UPDATE || "1").trim().toLowerCase();
  return flag !== "0" && flag !== "off" && flag !== "false" && engineReleaseBaseUrl() != null;
}

function osArchToken(): string | null {
  const plat = process.platform;
  const arch = process.arch; // Node: x64 | arm64 | …
  if (plat === "linux" && arch === "x64") return "linux-x64";
  if (plat === "win32" && arch === "x64") return "win-x64";
  if (plat === "darwin" && arch === "arm64") return "macos-arm64";
  if (plat === "darwin" && arch === "x64") return "macos-x64";
  return null;
}

function preferAccel(): "cuda" | "vulkan" | "cpu" {
  if (process.env.YSR_COMPUTE_MODE === "cpu") return "cpu";
  try {
    const smi = spawnSync("nvidia-smi", ["-L"], { encoding: "utf8", timeout: 5000 });
    if (smi.status === 0 && /GPU/i.test(smi.stdout || "")) return "cuda";
  } catch {
    /* ignore */
  }
  return process.platform === "linux" || process.platform === "win32" ? "vulkan" : "cpu";
}

function accelFallbacks(preferred: string): string[] {
  if (preferred === "cuda") return ["cuda", "vulkan", "cpu"];
  if (preferred === "vulkan") return ["vulkan", "cpu"];
  return ["cpu"];
}

function assetName(osArch: string, accel: string): string {
  return `ysr-engine-${osArch}-${accel}.tar.gz`;
}

function resolveAssetUrl(base: string, osArch: string, accel: string): string {
  const t = base.replace(/\/+$/, "");
  if (/\.(tar\.gz|tgz|zip)$/i.test(t)) return t;
  return `${t}/${assetName(osArch, accel)}`;
}

function stampPath(): string {
  return path.join(ysrHome(), STAMP);
}

function installDir(): string {
  return path.join(ysrHome(), "engine", "release");
}

function serverName(): string {
  return process.platform === "win32" ? "llama-server.exe" : "llama-server";
}

export function readEngineReleaseStamp(): EngineReleaseStamp | null {
  try {
    const p = stampPath();
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, "utf8")) as EngineReleaseStamp;
  } catch {
    return null;
  }
}

function writeStamp(stamp: EngineReleaseStamp): void {
  fs.mkdirSync(ysrHome(), { recursive: true });
  fs.writeFileSync(stampPath(), JSON.stringify(stamp, null, 2) + "\n");
}

/** Env token, else `gh auth token` (owner/dev machines while the repo is private). */
export function githubAuthToken(): string | null {
  const env = (
    process.env.GITHUB_TOKEN ||
    process.env.GH_TOKEN ||
    process.env.YODIA_GITHUB_TOKEN ||
    ""
  ).trim();
  if (env) return env;
  try {
    const r = spawnSync("gh", ["auth", "token"], {
      encoding: "utf8",
      timeout: 5000,
    });
    if (r.status === 0) {
      const t = (r.stdout || "").trim();
      if (t) return t;
    }
  } catch {
    /* ignore */
  }
  return null;
}

export type GithubReleaseDownloadRef = {
  owner: string;
  repo: string;
  /** `latest` or a tag like `v0.1.4` */
  tag: string;
  assetName: string;
};

/** Parse github.com/.../releases/{latest|download/TAG}/download/ASSET urls. */
export function parseGithubReleaseDownloadUrl(
  url: string,
): GithubReleaseDownloadRef | null {
  try {
    const u = new URL(url);
    if (!/^(www\.)?github\.com$/i.test(u.hostname)) return null;
    const parts = u.pathname.split("/").filter(Boolean);
    // owner/repo/releases/latest/download/NAME
    // owner/repo/releases/download/TAG/NAME
    if (parts.length < 5 || parts[2] !== "releases") return null;
    const owner = parts[0]!;
    const repo = parts[1]!;
    if (parts[3] === "latest" && parts[4] === "download" && parts[5]) {
      return { owner, repo, tag: "latest", assetName: parts[5]! };
    }
    if (parts[3] === "download" && parts[4] && parts[5]) {
      return { owner, repo, tag: parts[4]!, assetName: parts[5]! };
    }
    return null;
  } catch {
    return null;
  }
}

async function fetchGithubApiAsset(
  ref: GithubReleaseDownloadRef,
  token: string,
): Promise<Buffer> {
  const headers: Record<string, string> = {
    "User-Agent": "yodia-smart-router-engine-release",
    Accept: "application/vnd.github+json",
    Authorization: `Bearer ${token}`,
    "X-GitHub-Api-Version": "2022-11-28",
  };
  const releasePath =
    ref.tag === "latest"
      ? `https://api.github.com/repos/${ref.owner}/${ref.repo}/releases/latest`
      : `https://api.github.com/repos/${ref.owner}/${ref.repo}/releases/tags/${encodeURIComponent(ref.tag)}`;
  const metaRes = await fetch(releasePath, { headers, redirect: "follow" });
  if (!metaRes.ok) {
    throw new Error(`GitHub release meta HTTP ${metaRes.status} for ${releasePath}`);
  }
  const meta = (await metaRes.json()) as {
    assets?: Array<{ name?: string; url?: string }>;
  };
  const asset = (meta.assets || []).find((a) => a.name === ref.assetName);
  if (!asset?.url) {
    throw new Error(
      `Asset ${ref.assetName} not on ${ref.owner}/${ref.repo}@${ref.tag}`,
    );
  }
  const binHeaders: Record<string, string> = {
    "User-Agent": "yodia-smart-router-engine-release",
    Accept: "application/octet-stream",
    Authorization: `Bearer ${token}`,
    "X-GitHub-Api-Version": "2022-11-28",
  };
  const binRes = await fetch(asset.url, { headers: binHeaders, redirect: "follow" });
  if (!binRes.ok) {
    throw new Error(`GitHub asset HTTP ${binRes.status} for ${ref.assetName}`);
  }
  return Buffer.from(await binRes.arrayBuffer());
}

async function fetchBytes(url: string): Promise<Buffer> {
  const headers: Record<string, string> = {
    "User-Agent": "yodia-smart-router-engine-release",
    Accept: "application/octet-stream",
  };
  const token = githubAuthToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(url, { headers, redirect: "follow" });
  if (res.ok) return Buffer.from(await res.arrayBuffer());

  // Private repos 404 on browser_download_url even with a Bearer token —
  // resolve via the Releases API + asset id instead.
  const ref = parseGithubReleaseDownloadUrl(url);
  if (ref && token && (res.status === 404 || res.status === 403)) {
    return fetchGithubApiAsset(ref, token);
  }
  if (ref && !token && (res.status === 404 || res.status === 403)) {
    throw new Error(
      `HTTP ${res.status} for ${url} (private Release — set GITHUB_TOKEN / GH_TOKEN, or run gh auth login)`,
    );
  }
  throw new Error(`HTTP ${res.status} for ${url}`);
}

async function fetchOptionalSha256(assetUrl: string): Promise<string | null> {
  try {
    const raw = (await fetchBytes(`${assetUrl}.sha256`)).toString("utf8").trim();
    const hex = raw.split(/\s+/)[0];
    return /^[a-f0-9]{64}$/i.test(hex) ? hex.toLowerCase() : null;
  } catch {
    return null;
  }
}

function sha256Hex(buf: Buffer): string {
  return createHash("sha256").update(buf).digest("hex");
}

function extractTarGz(archive: Buffer, dest: string): void {
  fs.mkdirSync(dest, { recursive: true });
  const tmp = path.join(dest, `_archive_${process.pid}.tar.gz`);
  fs.writeFileSync(tmp, archive);
  try {
    const r = spawnSync("tar", ["-xzf", tmp, "-C", dest], { encoding: "utf8" });
    if (r.status !== 0) {
      throw new Error(r.stderr || r.stdout || `tar exit ${r.status}`);
    }
  } finally {
    try {
      fs.unlinkSync(tmp);
    } catch {
      /* ignore */
    }
  }
}

function findNamed(root: string, name: string): string | null {
  const stack = [root];
  while (stack.length) {
    const dir = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const e of entries) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) stack.push(p);
      else if (e.isFile() && e.name === name) return p;
    }
  }
  return null;
}

function copyBundle(srcDir: string, destDir: string): void {
  fs.mkdirSync(destDir, { recursive: true });
  for (const e of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (e.name.startsWith("_archive_")) continue;
    const from = path.join(srcDir, e.name);
    const to = path.join(destDir, e.name);
    if (e.isDirectory()) {
      copyBundle(from, to);
    } else {
      fs.copyFileSync(from, to);
      if (process.platform !== "win32") {
        try {
          fs.chmodSync(to, 0o755);
        } catch {
          /* ignore */
        }
      }
    }
  }
}

function linkManagedBin(serverPath: string): void {
  const binDir = path.join(ysrHome(), "bin");
  fs.mkdirSync(binDir, { recursive: true });
  const dest = path.join(binDir, serverName());
  try {
    fs.unlinkSync(dest);
  } catch {
    /* ignore */
  }
  if (process.platform === "win32") {
    fs.copyFileSync(serverPath, dest);
  } else {
    fs.symlinkSync(serverPath, dest);
  }
}

/** Parse `build N` from `llama-server --version` stdout/stderr. */
export function probeLlamaBuildNumber(binary: string): number | null {
  try {
    const r = spawnSync(binary, ["--version"], {
      encoding: "utf8",
      timeout: 8000,
      env: {
        ...process.env,
        LD_LIBRARY_PATH: [path.dirname(binary), process.env.LD_LIBRARY_PATH || ""]
          .filter(Boolean)
          .join(path.delimiter),
      },
    });
    const text = `${r.stdout || ""}\n${r.stderr || ""}`;
    const m = text.match(/build\s+(\d+)/i);
    if (m) return Number(m[1]);
  } catch {
    /* ignore */
  }
  return null;
}

export function minBuildForArchitecture(arch: string | undefined | null): number | null {
  if (!arch) return null;
  const key = arch.trim().toLowerCase();
  return ARCH_MIN_LLAMA_BUILD[key] ?? null;
}

export function binaryTooOldForArch(
  binary: string | null | undefined,
  arch: string | undefined | null,
): boolean {
  const need = minBuildForArchitecture(arch);
  if (need == null || !binary) return false;
  const have = probeLlamaBuildNumber(binary);
  if (have == null) return false;
  return have < need;
}

export function isUnknownArchitectureLoadError(msg: string | null | undefined): boolean {
  if (!msg) return false;
  return (
    /unknown model architecture/i.test(msg) ||
    /does not support architecture/i.test(msg)
  );
}

/**
 * Download matching engine tarball into ~/.yodia-smart-router/engine/release.
 * Returns absolute path to llama-server.
 */
export async function ensureEngineFromRelease(opts?: {
  force?: boolean;
}): Promise<{ path: string; accel: string; assetUrl: string; reused: boolean }> {
  const base = engineReleaseBaseUrl();
  if (!base) {
    throw new Error(
      "Engine release CDN disabled (set YSR_ENGINE_RELEASE to a Release download base)",
    );
  }
  const osArch = osArchToken();
  if (!osArch) {
    throw new Error(`No YSR engine asset for ${process.platform}/${process.arch}`);
  }
  const preferred = preferAccel();
  const destServer = path.join(installDir(), serverName());
  let lastErr = "";

  for (const accel of accelFallbacks(preferred)) {
    const assetUrl = resolveAssetUrl(base, osArch, accel);
    const stamp = readEngineReleaseStamp();
    if (
      !opts?.force &&
      stamp?.asset_url === assetUrl &&
      fs.existsSync(destServer)
    ) {
      const remoteSha = await fetchOptionalSha256(assetUrl);
      if (!remoteSha || stamp.sha256 === remoteSha) {
        linkManagedBin(destServer);
        return { path: destServer, accel, assetUrl, reused: true };
      }
    }

    let bytes: Buffer;
    try {
      bytes = await fetchBytes(assetUrl);
    } catch (e) {
      lastErr = `download ${assetUrl}: ${e instanceof Error ? e.message : String(e)}`;
      continue;
    }
    const expectSha = await fetchOptionalSha256(assetUrl);
    if (expectSha) {
      const got = sha256Hex(bytes);
      if (got !== expectSha) {
        lastErr = `sha256 mismatch for ${assetUrl}`;
        continue;
      }
    }

    const extractTmp = path.join(ysrHome(), "_temp_engine_extract");
    try {
      fs.rmSync(extractTmp, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
    extractTarGz(bytes, extractTmp);
    const found = findNamed(extractTmp, serverName());
    if (!found) {
      lastErr = `archive missing ${serverName()}: ${assetUrl}`;
      continue;
    }
    const bundle = path.dirname(found);
    try {
      fs.rmSync(installDir(), { recursive: true, force: true });
    } catch {
      /* ignore */
    }
    copyBundle(bundle, installDir());
    try {
      fs.rmSync(extractTmp, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
    if (!fs.existsSync(destServer)) {
      lastErr = `install missing ${serverName()}`;
      continue;
    }
    let llamaTag: string | null = null;
    try {
      const tagFile = path.join(installDir(), "YSR_ENGINE_LLAMA_TAG.txt");
      if (fs.existsSync(tagFile)) llamaTag = fs.readFileSync(tagFile, "utf8").trim();
    } catch {
      /* ignore */
    }
    writeStamp({
      asset_url: assetUrl,
      sha256: expectSha || sha256Hex(bytes),
      accel,
      llama_tag: llamaTag,
      installed_at_unix: Math.floor(Date.now() / 1000),
    });
    linkManagedBin(destServer);
    return { path: destServer, accel, assetUrl, reused: false };
  }

  throw new Error(lastErr || `No engine asset for ${osArch} (tried ${accelFallbacks(preferred).join(",")})`);
}

export async function engineReleaseUpdateAvailable(): Promise<boolean> {
  const base = engineReleaseBaseUrl();
  if (!base) return false;
  const osArch = osArchToken();
  if (!osArch) return false;
  const stamp = readEngineReleaseStamp();
  const accel = stamp?.accel || preferAccel();
  const assetUrl = resolveAssetUrl(base, osArch, accel);
  if (!stamp || stamp.asset_url !== assetUrl) return true;
  const remote = await fetchOptionalSha256(assetUrl);
  if (!remote) return !fs.existsSync(path.join(installDir(), serverName()));
  return stamp.sha256 !== remote;
}

/**
 * Controlled decode-speed sweep.
 *
 * Launches llama-server once per candidate configuration, runs a fixed decode
 * workload, and reports tok/s from the server's own timings. Isolates which
 * launch knob actually moves the number instead of guessing.
 */
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

function resolveLlamaDir(): string {
  const env = (process.env.YSR_LLAMA_DIR || "").trim();
  if (env && fs.existsSync(path.join(env, "llama-server"))) return env;
  const root = path.join(os.homedir(), ".lmstudio/extensions/backends");
  if (!fs.existsSync(root)) {
    throw new Error("Set YSR_LLAMA_DIR to a llama.cpp backend directory");
  }
  const dirs = fs
    .readdirSync(root)
    .filter((d) => d.startsWith("llama.cpp-linux-") && d.includes("nvidia-cuda"))
    .map((d) => path.join(root, d))
    .filter((d) => fs.existsSync(path.join(d, "llama-server")))
    .sort();
  const pick = dirs.at(-1);
  if (!pick) throw new Error("Set YSR_LLAMA_DIR to a llama.cpp backend directory");
  return pick;
}

const BACKEND = resolveLlamaDir();
const SERVER = `${BACKEND}/llama-server`;
const PORT = 18999;

type Candidate = { label: string; args: string[] };

async function waitHealthy(timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/health`);
      if (r.ok) return true;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 700));
  }
  return false;
}

type Timings = {
  predicted_per_second?: number;
  prompt_per_second?: number;
  predicted_n?: number;
};

async function decodeRun(nPredict: number, prompt: string): Promise<Timings | null> {
  try {
    const r = await fetch(`http://127.0.0.1:${PORT}/completion`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        prompt,
        n_predict: nPredict,
        temperature: 0,
        cache_prompt: false,
      }),
    });
    if (!r.ok) return null;
    const j = (await r.json()) as { timings?: Timings };
    return j.timings || null;
  } catch {
    return null;
  }
}

async function runCandidate(
  model: string,
  c: Candidate,
  ctx: number,
  ngl: number,
): Promise<{ label: string; tps: number; ppSec: number; note: string }> {
  const args = [
    "-m",
    model,
    "--host",
    "127.0.0.1",
    "--port",
    String(PORT),
    "-c",
    String(ctx),
    "-ngl",
    String(ngl),
    "-np",
    "1",
    ...c.args,
  ];
  let child: ChildProcess | null = null;
  try {
    child = spawn(SERVER, args, {
      stdio: ["ignore", "ignore", "ignore"],
      env: { ...process.env, LD_LIBRARY_PATH: `${BACKEND}:${process.env.LD_LIBRARY_PATH || ""}` },
    });
    const ok = await waitHealthy(240_000);
    if (!ok) return { label: c.label, tps: 0, ppSec: 0, note: "load timeout" };

    /* Warm the kernels, then take the best of three timed decodes. */
    await decodeRun(32, "Hello");
    let best = 0;
    let pp = 0;
    for (let i = 0; i < 3; i++) {
      const t = await decodeRun(
        192,
        "Write a detailed technical explanation of memory bandwidth limits in GPUs.",
      );
      if (t?.predicted_per_second && t.predicted_per_second > best) {
        best = t.predicted_per_second;
        pp = t.prompt_per_second || 0;
      }
    }
    return { label: c.label, tps: best, ppSec: pp, note: best ? "" : "no timings" };
  } finally {
    if (child?.pid) {
      try {
        process.kill(-child.pid, "SIGKILL");
      } catch {
        try {
          child.kill("SIGKILL");
        } catch {
          /* already gone */
        }
      }
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

async function main() {
  const model = process.argv[2]!;
  const ctx = Number(process.argv[3] || 65536);
  const ngl = Number(process.argv[4] || 64);
  const mmproj = process.argv[5] || "";
  if (!model || !fs.existsSync(model)) throw new Error("model path required");

  const base = ["--jinja", "-fa", "on", "-b", "2048", "-ub", "512", "-t", "12", "-tb", "18"];
  const withMm = mmproj ? ["--mmproj", mmproj] : [];

  const all: Candidate[] = [
    { label: "prod (q8 KV, ngram8, mmproj)", args: [...base, ...withMm, "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "ngram-cache", "--spec-draft-n-max", "8", "--cont-batching", "--cache-reuse", "256"] },
    { label: "q8 KV, no spec", args: [...base, ...withMm, "-ctk", "q8_0", "-ctv", "q8_0"] },
    { label: "f16 KV, no spec", args: [...base, ...withMm] },
    { label: "f16 KV, no spec, no mmproj", args: [...base] },
    { label: "f16 KV, ngram8", args: [...base, ...withMm, "--spec-type", "ngram-cache", "--spec-draft-n-max", "8"] },
    { label: "f16 KV, ngram16", args: [...base, ...withMm, "--spec-type", "ngram-cache", "--spec-draft-n-max", "16"] },
    { label: "f16 KV, fa off", args: ["--jinja", "-b", "2048", "-ub", "512", "-t", "12", "-tb", "18", ...withMm] },
    { label: "f16 KV, ub2048", args: ["--jinja", "-fa", "on", "-b", "4096", "-ub", "2048", "-t", "12", "-tb", "18", ...withMm] },
  ];

  const candidates = process.env.QUICK === "1" ? all.slice(0, 2) : all;
  const results: Array<{ label: string; tps: number; ppSec: number; note: string }> = [];
  for (const c of candidates) {
    const r = await runCandidate(model, c, ctx, ngl);
    results.push(r);
    console.log(`${r.tps.toFixed(1).padStart(7)} tok/s  pp=${r.ppSec.toFixed(0).padStart(6)}  ${r.label} ${r.note}`);
  }
  results.sort((a, b) => b.tps - a.tps);
  console.log("\n=== ranked ===");
  for (const r of results) console.log(`${r.tps.toFixed(1).padStart(7)} tok/s  ${r.label}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

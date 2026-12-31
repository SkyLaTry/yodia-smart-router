/**
 * Per-pass vs per-token cost probe.
 *
 * Runs N concurrent decode streams against one server. If the throughput floor
 * comes from a fixed cost paid once per forward pass, aggregate tok/s rises
 * nearly linearly with N while each stream keeps its single-stream rate. That
 * is also the exact mechanism speculative decoding exploits, so this measures
 * the headroom speculation could recover.
 */
import { spawn } from "node:child_process";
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
const PORT = 18997;

async function main() {
  const model = process.argv[2]!;
  const ctx = Number(process.argv[3] || 32768);
  const slots = Number(process.argv[4] || 4);
  const log = fs.openSync("/tmp/parallel-server.log", "w");

  const child = spawn(
    `${BACKEND}/llama-server`,
    [
      "-m", model,
      "--host", "127.0.0.1",
      "--port", String(PORT),
      "-c", String(ctx * slots),
      "-ngl", "999",
      "-np", String(slots),
      "--jinja", "-fa", "on",
      "-b", "2048", "-ub", "512",
      "-t", "12", "-tb", "18",
      "--cont-batching",
    ],
    {
      stdio: ["ignore", log, log],
      env: { ...process.env, LD_LIBRARY_PATH: `${BACKEND}:${process.env.LD_LIBRARY_PATH || ""}` },
    },
  );

  const deadline = Date.now() + 300_000;
  let up = false;
  while (Date.now() < deadline) {
    try {
      if ((await fetch(`http://127.0.0.1:${PORT}/health`)).ok) {
        up = true;
        break;
      }
    } catch {
      /* loading */
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  if (!up) {
    console.log("RESULT load-timeout");
    child.kill("SIGKILL");
    return;
  }

  const one = async (seed: number, n: number) => {
    const r = await fetch(`http://127.0.0.1:${PORT}/completion`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        prompt: `Topic ${seed}: explain memory bandwidth in modern accelerators.`,
        n_predict: n,
        temperature: 0,
        cache_prompt: false,
        ignore_eos: true,
      }),
    });
    const j = (await r.json()) as { timings?: Record<string, number> };
    return j.timings?.predicted_per_second || 0;
  };

  await one(0, 32);

  for (const conc of [1, 2, 4, 8].filter((c) => c <= slots || c === 1)) {
    const t0 = Date.now();
    const rates = await Promise.all(
      Array.from({ length: conc }, (_, i) => one(i + 1, 192)),
    );
    const wall = (Date.now() - t0) / 1000;
    const aggregate = (conc * 192) / wall;
    const perStream = rates.reduce((a, b) => a + b, 0) / rates.length;
    console.log(
      `concurrency=${String(conc).padStart(2)}  per-stream=${perStream.toFixed(1).padStart(6)} tok/s  ` +
        `aggregate=${aggregate.toFixed(1).padStart(6)} tok/s  wall=${wall.toFixed(2)}s`,
    );
  }
  child.kill("SIGKILL");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

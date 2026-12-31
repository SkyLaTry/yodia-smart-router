/**
 * Single-configuration decode measurement with offload verification.
 *
 * Reports tok/s alongside the server's own layer-offload lines and the VRAM
 * actually consumed, so a slow result can be attributed to placement rather
 * than guessed at.
 *
 * Uses Node `http` (not curl): OpenSnitch/firewall often DROP curl→localhost
 * while the Engine is fine. Bun's fetch/TCP to this llama.cpp can hang; the
 * `http` module works under both Node and Bun.
 */
import { spawn } from "node:child_process";
import { execFileSync } from "node:child_process";
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

function httpGet(
  port: number,
  urlPath: string,
  timeoutMs = 2000,
): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const req = http.get(
      { host: "127.0.0.1", port, path: urlPath, timeout: timeoutMs },
      (res) => {
        let body = "";
        res.on("data", (c) => (body += c));
        res.on("end", () =>
          resolve({ status: res.statusCode || 0, body }),
        );
      },
    );
    req.on("error", reject);
    req.on("timeout", () => {
      req.destroy();
      reject(new Error("timeout"));
    });
  });
}

function httpJson(
  port: number,
  urlPath: string,
  body: unknown,
  timeoutMs = 600_000,
): Promise<Record<string, unknown>> {
  const data = JSON.stringify(body);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: "127.0.0.1",
        port,
        path: urlPath,
        method: "POST",
        headers: {
          "content-type": "application/json",
          "content-length": Buffer.byteLength(data),
        },
        timeout: timeoutMs,
      },
      (res) => {
        let raw = "";
        res.on("data", (c) => (raw += c));
        res.on("end", () => {
          try {
            resolve(JSON.parse(raw) as Record<string, unknown>);
          } catch (e) {
            reject(new Error(raw.slice(0, 400)));
          }
        });
      },
    );
    req.on("error", reject);
    req.on("timeout", () => {
      req.destroy();
      reject(new Error("timeout"));
    });
    req.write(data);
    req.end();
  });
}

/** Override to A/B a self-built llama.cpp against the managed engine. */
const BACKEND =
  process.env.YSR_BENCH_BACKEND ||
  path.join(process.env.YSR_HOME || path.join(os.homedir(), ".yodia-smart-router"), "bin");
const PORT = Number(process.env.YSR_BENCH_PORT || 18998);

function vramUsedMiB(): number {
  try {
    const out = execFileSync(
      "nvidia-smi",
      ["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
      { encoding: "utf8" },
    );
    return Number(out.trim().split("\n")[0]) || 0;
  } catch {
    return 0;
  }
}

async function main() {
  const model = process.argv[2]!;
  const ctx = Number(process.argv[3] || 65536);
  const ngl = Number(process.argv[4] || 999);
  const extra = process.argv.slice(5);
  const logPath = "/tmp/measure-server.log";

  const before = vramUsedMiB();
  const log = fs.openSync(logPath, "w");
  const args = [
    "-m", model,
    "--host", "127.0.0.1",
    "--port", String(PORT),
    "-c", String(ctx),
    "-ngl", String(ngl),
    "-np", "1",
    "--jinja",
    "-fa", "on",
    "-b", "2048", "-ub", "512",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "--no-host",
    ...extra,
  ];
  console.log("args:", args.join(" "));
  const child = spawn(`${BACKEND}/llama-server`, args, {
    stdio: ["ignore", log, log],
    env: { ...process.env, LD_LIBRARY_PATH: `${BACKEND}:${process.env.LD_LIBRARY_PATH || ""}` },
  });

  const deadline = Date.now() + 300_000;
  let up = false;
  while (Date.now() < deadline) {
    try {
      const r = await httpGet(PORT, "/health", 2000);
      if (r.status >= 200 && r.status < 300) {
        up = true;
        break;
      }
    } catch {
      /* still loading */
    }
    await new Promise((r) => setTimeout(r, 1000));
  }

  if (!up) {
    console.log("RESULT load-timeout");
    child.kill("SIGKILL");
    return;
  }

  const after = vramUsedMiB();
  const run = async (n: number) => {
    return httpJson(PORT, "/completion", {
      prompt:
        "Explain in detail how GPU memory bandwidth limits transformer inference.",
      n_predict: n,
      temperature: 0,
      cache_prompt: false,
      ignore_eos: true,
    });
  };

  await run(32);
  let best = 0;
  let bestT: Record<string, unknown> | undefined;
  for (let i = 0; i < 3; i++) {
    const j = await run(256);
    const timings = (j.timings || {}) as Record<string, number>;
    const tps = timings.predicted_per_second || 0;
    if (tps > best) {
      best = tps;
      bestT = timings;
    }
  }

  console.log(`RESULT tok/s=${best.toFixed(2)} vram_delta_MiB=${after - before}`);
  if (bestT) console.log("timings:", JSON.stringify(bestT));
  const text = fs.readFileSync(logPath, "utf8");
  for (const line of text.split("\n")) {
    if (/offload|layers|CUDA0 model buffer|KV self|graph|compute buffer|n_ctx/i.test(line)) {
      console.log("srv|", line.trim());
    }
  }
  child.kill("SIGKILL");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

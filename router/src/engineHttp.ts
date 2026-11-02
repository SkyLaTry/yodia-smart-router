/**
 * ExactPath HTTP from the router process.
 *
 * Prefer UNIX socket (default) so deny-by-default TCP firewalls cannot wedge
 * health/chat. Falls back to TCP 127.0.0.1:port when YSR_ENGINE_TCP=1.
 */
import http from "node:http";
import fs from "node:fs";
import { execSync } from "node:child_process";
import {
  enginePort,
  engineSocketPath,
  engineUseUnixSocket,
  isExactPathEngineUrl,
} from "./paths.js";

export type EngineHttpResult = {
  ok: boolean;
  status: number;
  body: Buffer;
};

function urlToPath(urlOrPath: string): string {
  if (urlOrPath.startsWith("/")) return urlOrPath;
  try {
    const u = new URL(urlOrPath);
    return `${u.pathname}${u.search}`;
  } catch {
    return urlOrPath;
  }
}

/**
 * One async HTTP request to ExactPath. Never uses sync execFileSync — that
 * blocked the router event loop and froze :18765 during health waits.
 */
export function engineHttpRequest(
  urlOrPath: string,
  opts?: {
    method?: string;
    headers?: Record<string, string>;
    body?: string | Buffer;
    timeoutMs?: number;
    signal?: AbortSignal;
  },
): Promise<EngineHttpResult> {
  const pathOnly = urlToPath(urlOrPath);
  const method = (opts?.method || "GET").toUpperCase();
  const timeoutMs = Math.max(200, opts?.timeoutMs ?? 3_000);
  const useSock = engineUseUnixSocket();
  const sock = useSock ? engineSocketPath() : null;

  return new Promise((resolve) => {
    if (sock && !fs.existsSync(sock)) {
      resolve({ ok: false, status: 0, body: Buffer.alloc(0) });
      return;
    }
    const headers: Record<string, string> = { ...(opts?.headers || {}) };
    if (opts?.body != null && headers["content-length"] == null) {
      const len = Buffer.isBuffer(opts.body)
        ? opts.body.length
        : Buffer.byteLength(opts.body);
      headers["content-length"] = String(len);
    }
    const reqOpts: http.RequestOptions = sock
      ? {
          socketPath: sock,
          path: pathOnly,
          method,
          headers,
        }
      : {
          hostname: "127.0.0.1",
          port: enginePort(),
          path: pathOnly,
          method,
          headers,
        };
    const req = http.request(reqOpts, (res) => {
      const chunks: Buffer[] = [];
      res.on("data", (c) => chunks.push(c as Buffer));
      res.on("end", () => {
        const status = res.statusCode ?? 0;
        resolve({
          ok: status >= 200 && status < 300,
          status,
          body: Buffer.concat(chunks),
        });
      });
    });
    const onAbort = () => {
      req.destroy();
      resolve({ ok: false, status: 0, body: Buffer.alloc(0) });
    };
    opts?.signal?.addEventListener("abort", onAbort, { once: true });
    req.setTimeout(timeoutMs, () => {
      req.destroy();
      resolve({ ok: false, status: 0, body: Buffer.alloc(0) });
    });
    req.on("error", () => {
      resolve({ ok: false, status: 0, body: Buffer.alloc(0) });
    });
    if (opts?.body != null) req.write(opts.body);
    req.end();
  });
}

/** GET /health or /v1/models — true on HTTP 2xx. */
export async function engineHttpOk(
  urlOrPath: string,
  timeoutMs = 2_000,
): Promise<boolean> {
  const r = await engineHttpRequest(urlOrPath, { timeoutMs, method: "GET" });
  return r.ok;
}

/** Response-shaped fetch for localAwareFetch when targeting ExactPath. */
export async function engineHttpFetch(
  url: string,
  init?: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
    signal?: AbortSignal;
    timeoutMs?: number;
  },
): Promise<Response> {
  if (!isExactPathEngineUrl(url) && !url.startsWith("/")) {
    throw new Error(`engineHttpFetch: not an ExactPath URL: ${url}`);
  }
  const r = await engineHttpRequest(url, {
    method: init?.method,
    headers: init?.headers,
    body: init?.body,
    signal: init?.signal,
    timeoutMs: init?.timeoutMs ?? 600_000,
  });
  if (r.status === 0) {
    throw new Error(
      engineUseUnixSocket()
        ? `ExactPath UDS unreachable (${engineSocketPath()})`
        : `ExactPath TCP unreachable (127.0.0.1:${enginePort()})`,
    );
  }
  return new Response(new Uint8Array(r.body), {
    status: r.status,
    headers: { "content-type": "application/json" },
  });
}

/** True when ExactPath listener is up (sock file or TCP port). */
export function engineListenerPresent(): boolean {
  if (engineUseUnixSocket()) {
    try {
      return fs.existsSync(engineSocketPath());
    } catch {
      return false;
    }
  }
  try {
    const out = execSync(
      `ss -ltnp 'sport = :${enginePort()}' 2>/dev/null || true`,
      { encoding: "utf8" },
    );
    return /pid=\d+/.test(out);
  } catch {
    return false;
  }
}

export function unlinkEngineSocket(): void {
  if (!engineUseUnixSocket()) return;
  const sock = engineSocketPath();
  try {
    if (fs.existsSync(sock)) fs.unlinkSync(sock);
  } catch {
    /* ignore */
  }
}

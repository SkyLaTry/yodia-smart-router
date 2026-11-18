/**
 * Local HTTP with firewall-resilient fallbacks.
 *
 * ExactPath (127.0.0.1:enginePort) prefers UNIX-socket Node http (see
 * engineHttp.ts) so OpenSnitch/sandbox TCP deny cannot wedge health/chat.
 * Other loopback URLs still use node → curl → python ladder.
 */
import { spawn, spawnSync } from "node:child_process";
import { Readable } from "node:stream";
import { engineHttpFetch } from "./engineHttp.js";
import { isExactPathEngineUrl } from "./paths.js";

export type LocalFetchInit = {
  method?: string;
  headers?: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
  /** Hard cap for curl/python (ms). Default 8000. */
  timeoutMs?: number;
};

function headerLines(headers?: Record<string, string>): string[] {
  const out: string[] = [];
  for (const [k, v] of Object.entries(headers || {})) {
    out.push("-H", `${k}: ${v}`);
  }
  return out;
}

function curlFetch(url: string, init?: LocalFetchInit): Response {
  const method = (init?.method || "GET").toUpperCase();
  const timeoutSec = Math.max(1, Math.ceil((init?.timeoutMs ?? 8_000) / 1000));
  const args = [
    "-sS",
    "-L",
    "--max-time",
    String(timeoutSec),
    "-X",
    method,
    ...headerLines(init?.headers),
  ];
  if (init?.body != null) {
    args.push("--data-binary", init.body);
  }
  args.push("-w", "\n%{http_code}", url);
  const r = spawnSync("curl", args, {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (r.error || (r.status !== 0 && r.status !== null)) {
    const err = (r.stderr?.toString("utf8") || r.error?.message || "curl failed").trim();
    throw new Error(err || `curl exit ${r.status}`);
  }
  const raw = r.stdout as Buffer;
  const text = raw.toString("utf8");
  const nl = text.lastIndexOf("\n");
  if (nl < 0) throw new Error("curl: missing status trailer");
  const body = text.slice(0, nl);
  const status = Number(text.slice(nl + 1).trim()) || 0;
  if (!status) throw new Error("curl: bad status");
  return new Response(body, {
    status,
    headers: { "content-type": "application/json" },
  });
}

function pythonFetch(url: string, init?: LocalFetchInit): Response {
  const method = (init?.method || "GET").toUpperCase();
  const timeoutSec = Math.max(1, Math.ceil((init?.timeoutMs ?? 8_000) / 1000));
  const headers = init?.headers || {};
  const body = init?.body ?? null;
  const script = `
import json, sys, urllib.request
url = sys.argv[1]
method = sys.argv[2]
timeout = float(sys.argv[3])
headers = json.loads(sys.argv[4])
body = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "" else None
data = body.encode("utf-8") if body is not None else None
req = urllib.request.Request(url, data=data, headers=headers, method=method)
try:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        print(resp.status)
        sys.stdout.buffer.write(raw)
except Exception as e:
    sys.stderr.write(str(e))
    sys.exit(1)
`;
  const args = [
    "-c",
    script,
    url,
    method,
    String(timeoutSec),
    JSON.stringify(headers),
  ];
  if (body != null) args.push(body);
  else args.push("");
  const r = spawnSync("python3", args, {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (r.error || r.status !== 0) {
    const err = (r.stderr?.toString("utf8") || r.error?.message || "python fetch failed").trim();
    throw new Error(err || `python exit ${r.status}`);
  }
  const raw = r.stdout as Buffer;
  const nl = raw.indexOf(0x0a);
  if (nl < 0) throw new Error("python: missing status line");
  const status = Number(raw.subarray(0, nl).toString("utf8").trim()) || 0;
  const bodyBuf = raw.subarray(nl + 1);
  if (!status) throw new Error("python: bad status");
  return new Response(new Uint8Array(bodyBuf), {
    status,
    headers: { "content-type": "application/json" },
  });
}

/**
 * Prefer Node fetch; on failure try curl then python urllib.
 * ExactPath URLs use UDS/TCP via engineHttp (no sync curl wedge).
 */
export async function localAwareFetch(
  url: string,
  init?: LocalFetchInit,
): Promise<Response> {
  if (isExactPathEngineUrl(url)) {
    return engineHttpFetch(url, init);
  }
  const errors: string[] = [];
  try {
    const r = await fetch(url, {
      method: init?.method,
      headers: init?.headers,
      body: init?.body,
      signal: init?.signal,
    });
    return r;
  } catch (e) {
    errors.push(`node: ${e instanceof Error ? e.message : String(e)}`);
  }
  try {
    return curlFetch(url, init);
  } catch (e) {
    errors.push(`curl: ${e instanceof Error ? e.message : String(e)}`);
  }
  try {
    return pythonFetch(url, init);
  } catch (e) {
    errors.push(`python: ${e instanceof Error ? e.message : String(e)}`);
  }
  throw new Error(`localAwareFetch failed for ${url}: ${errors.join(" | ")}`);
}

/**
 * Streaming POST/GET for chat completions.
 * ExactPath: Node http (UDS or TCP). Else: curl -N with fallbacks.
 */
export async function localAwareFetchStream(
  url: string,
  init?: LocalFetchInit,
): Promise<Response> {
  if (isExactPathEngineUrl(url)) {
    // Non-SSE buffered path still works for engine; stream uses same socket.
    // For true SSE we use Node http and pipe — see engineHttpStream below.
    const { engineHttpStream } = await import("./engineHttpStream.js");
    return engineHttpStream(url, init);
  }
  const method = (init?.method || "GET").toUpperCase();
  const timeoutSec = Math.max(
    60,
    Math.ceil((init?.timeoutMs ?? 600_000) / 1000),
  );
  // Try Node fetch first (stream body).
  try {
    const r = await fetch(url, {
      method: init?.method,
      headers: init?.headers,
      body: init?.body,
      signal: init?.signal,
    });
    if (r.ok || r.status > 0) return r;
  } catch {
    /* fall through */
  }
  // curl -N streaming
  return new Promise((resolve, reject) => {
    const args = [
      "-sS",
      "-N",
      "-L",
      "--max-time",
      String(timeoutSec),
      "-X",
      method,
      ...headerLines(init?.headers),
    ];
    if (init?.body != null) args.push("--data-binary", init.body);
    args.push(url);
    const child = spawn("curl", args, { stdio: ["ignore", "pipe", "pipe"] });
    const stream = Readable.toWeb(child.stdout!) as ReadableStream;
    let settled = false;
    const onAbort = () => {
      try {
        child.kill();
      } catch {
        /* ignore */
      }
      if (!settled) {
        settled = true;
        reject(new Error("aborted"));
      }
    };
    init?.signal?.addEventListener("abort", onAbort, { once: true });
    child.stderr?.on("data", () => {
      /* absorb */
    });
    child.on("close", () => {
      init?.signal?.removeEventListener("abort", onAbort);
    });
    child.on("error", (e) => {
      init?.signal?.removeEventListener("abort", onAbort);
      if (!settled) {
        settled = true;
        reject(e);
      }
    });
    // Assume 200 once stdout starts; curl status unknown for -N without -w.
    settled = true;
    resolve(
      new Response(stream, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
    );
  });
}

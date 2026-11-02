/**
 * Streaming ExactPath HTTP (UDS or TCP) for chat completions SSE.
 */
import http from "node:http";
import fs from "node:fs";
import { Readable } from "node:stream";
import {
  enginePort,
  engineSocketPath,
  engineUseUnixSocket,
} from "./paths.js";
import type { LocalFetchInit } from "./localFetch.js";

function urlToPath(urlOrPath: string): string {
  if (urlOrPath.startsWith("/")) return urlOrPath;
  try {
    const u = new URL(urlOrPath);
    return `${u.pathname}${u.search}`;
  } catch {
    return urlOrPath;
  }
}

export function engineHttpStream(
  url: string,
  init?: LocalFetchInit,
): Promise<Response> {
  const pathOnly = urlToPath(url);
  const method = (init?.method || "GET").toUpperCase();
  const timeoutMs = Math.max(60_000, init?.timeoutMs ?? 600_000);
  const useSock = engineUseUnixSocket();
  const sock = useSock ? engineSocketPath() : null;

  return new Promise((resolve, reject) => {
    if (sock && !fs.existsSync(sock)) {
      reject(new Error(`ExactPath socket missing: ${sock}`));
      return;
    }
    const headers: Record<string, string> = { ...(init?.headers || {}) };
    if (init?.body != null && headers["content-length"] == null) {
      headers["content-length"] = String(Buffer.byteLength(init.body));
    }
    const reqOpts: http.RequestOptions = sock
      ? { socketPath: sock, path: pathOnly, method, headers }
      : {
          hostname: "127.0.0.1",
          port: enginePort(),
          path: pathOnly,
          method,
          headers,
        };
    const req = http.request(reqOpts, (res) => {
      const web = Readable.toWeb(res) as ReadableStream;
      resolve(
        new Response(web, {
          status: res.statusCode ?? 0,
          headers: {
            "content-type":
              res.headers["content-type"] || "text/event-stream",
          },
        }),
      );
    });
    init?.signal?.addEventListener(
      "abort",
      () => {
        req.destroy();
        reject(new Error("aborted"));
      },
      { once: true },
    );
    req.setTimeout(timeoutMs, () => {
      req.destroy();
      reject(new Error("ExactPath stream timeout"));
    });
    req.on("error", reject);
    if (init?.body != null) req.write(init.body);
    req.end();
  });
}

import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import path from "node:path";
import { upsertCatalogModel, slugFromUrl, type CatalogModel } from "./catalog.js";
import { readGgufMeta } from "./gguf.js";
import { findSiblingMmproj } from "./lmsImport.js";
import { ensureYsrDirs, modelsDir } from "./paths.js";

export type PullProgress = {
  bytes: number;
  total: number | null;
  path: string;
};

/**
 * Download a GGUF (or any file) into the Engine model cache.
 * Follows redirects (Hugging Face). Does not require LMS/Ollama.
 */
export async function pullModel(opts: {
  url: string;
  id?: string;
  name?: string;
  onProgress?: (p: PullProgress) => void;
}): Promise<CatalogModel> {
  ensureYsrDirs();
  const id = (opts.id || slugFromUrl(opts.url)).trim();
  const dest = path.join(modelsDir(), `${id}.gguf`);
  const partial = `${dest}.partial`;

  await downloadToFile(opts.url, partial, opts.onProgress);
  fs.renameSync(partial, dest);
  const st = fs.statSync(dest);
  let context_length: number | undefined;
  try {
    context_length = readGgufMeta(dest).contextLength;
  } catch {
    /* optional */
  }
  const mmproj = findSiblingMmproj(dest);
  const row: CatalogModel = {
    id,
    name: opts.name || id,
    path: dest,
    source_url: opts.url,
    bytes: st.size,
    installed_at: new Date().toISOString(),
    ...(context_length ? { context_length } : {}),
    ...(mmproj ? { mmproj_path: mmproj } : {}),
  };
  upsertCatalogModel(row);
  return row;
}

function downloadToFile(
  url: string,
  dest: string,
  onProgress?: (p: PullProgress) => void,
  redirects = 0,
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (redirects > 8) {
      reject(new Error("Too many redirects"));
      return;
    }
    const lib = url.startsWith("https:") ? https : http;
    const req = lib.get(
      url,
      {
        headers: {
          "user-agent": "yodia-smart-router/0.1",
          accept: "*/*",
        },
      },
      (res) => {
        const status = res.statusCode || 0;
        if ([301, 302, 303, 307, 308].includes(status) && res.headers.location) {
          const next = new URL(res.headers.location, url).toString();
          res.resume();
          downloadToFile(next, dest, onProgress, redirects + 1).then(resolve, reject);
          return;
        }
        if (status !== 200) {
          reject(new Error(`Download failed HTTP ${status} for ${url}`));
          res.resume();
          return;
        }
        const total = res.headers["content-length"]
          ? Number(res.headers["content-length"])
          : null;
        const out = fs.createWriteStream(dest);
        let bytes = 0;
        res.on("data", (chunk: Buffer) => {
          bytes += chunk.length;
          onProgress?.({ bytes, total, path: dest });
        });
        res.pipe(out);
        out.on("finish", () => {
          out.close();
          resolve();
        });
        out.on("error", reject);
        res.on("error", reject);
      },
    );
    req.on("error", reject);
  });
}

/** Well-known tiny GGUF for smoke tests (Hugging Face). */
export const SMOKE_GGUF_URL =
  process.env.YSR_SMOKE_GGUF_URL ||
  "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q2_K.gguf";

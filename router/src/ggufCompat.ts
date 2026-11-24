/**
 * Stock llama.cpp / Yodia managed llama-server reject Prism-private packings.
 * PQ2_0 = ggml type 142, PTQ1_0 = 143 — need PrismML binaries (or use Q2_0 packing).
 * @see https://docs.prismml.com/download/formats
 */

import fs from "node:fs";
import { readGgufMeta, type GgufMeta } from "./gguf.js";

/** Upstream GGML_TYPE_COUNT ~44; Prism forks reserve 142/143. */
export const PRISM_PRIVATE_GGML_TYPES: ReadonlyMap<number, string> = new Map([
  [142, "PQ2_0"],
  [143, "PTQ1_0"],
]);

/** Filename / id hints when GGUF meta is not yet read. */
const PRISM_PRIVATE_NAME_RE = /(?:^|[-_.])(PQ2_0|PTQ1_0)(?:[-_.]|$)/i;

export type GgufRuntimeCompat = {
  ok: boolean;
  /** Dominant unsupported type id when not ok */
  typeId?: number;
  packing?: string;
  reasons: string[];
  message?: string;
};

export function packingHintFromName(nameOrPath: string): string | null {
  const m = PRISM_PRIVATE_NAME_RE.exec(nameOrPath.replace(/\\/g, "/"));
  return m ? m[1]!.toUpperCase().replace("PQ2_0", "PQ2_0") : null;
}

export function looksLikePrismPrivatePacking(nameOrPath: string): boolean {
  return packingHintFromName(nameOrPath) != null;
}

export function inspectGgufRuntimeCompat(meta: GgufMeta): GgufRuntimeCompat {
  const reasons: string[] = [];
  const seen = new Map<number, number>();
  for (const t of meta.tensors || []) {
    const id = Number(t.type);
    if (!PRISM_PRIVATE_GGML_TYPES.has(id)) continue;
    seen.set(id, (seen.get(id) || 0) + 1);
  }
  if (seen.size === 0) {
    const nameHint = packingHintFromName(meta.path || meta.name || "");
    if (nameHint) {
      /* Name says PQ2 but tensors lack 142 — still warn; loader may fail later. */
      reasons.push(`filename_hint_${nameHint}`);
    }
    return { ok: true, reasons };
  }
  const [typeId, count] = [...seen.entries()].sort((a, b) => b[1] - a[1])[0]!;
  const packing = PRISM_PRIVATE_GGML_TYPES.get(typeId)!;
  reasons.push(`ggml_type_${typeId}_${packing}`, `tensors_${count}`);
  return {
    ok: false,
    typeId,
    packing,
    reasons,
    message:
      `GGUF uses Prism-private packing ${packing} (ggml type ${typeId}) which ` +
      `stock llama-server / LM Studio backends cannot load. Use PrismML llama.cpp ` +
      `binaries (YSR_LLAMA_SERVER=…), or import a Q2_0 / Q1_0 packing instead of PQ2_0/PTQ1_0.`,
  };
}

export function inspectGgufPathRuntimeCompat(ggufPath: string): GgufRuntimeCompat {
  try {
    return inspectGgufRuntimeCompat(readGgufMeta(ggufPath));
  } catch (err) {
    const hint = packingHintFromName(ggufPath);
    if (hint) {
      return {
        ok: false,
        packing: hint,
        reasons: ["gguf_meta_read_failed", `filename_hint_${hint}`],
        message:
          `Could not read GGUF meta for ${ggufPath}, but the name looks like ` +
          `Prism-private ${hint}. Stock llama-server usually cannot load it.`,
      };
    }
    return {
      ok: true,
      reasons: ["gguf_meta_read_failed"],
      message: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Path/name heuristic: this binary looks like a PrismML fork (not stock LMS).
 * Used for capability scoring — does **not** honor YSR_ALLOW_PRISM_PACKING
 * (that override would mark every candidate "Prism-capable" and break ranking).
 */
export function llamaBinaryLooksLikePrismFork(
  binaryPath: string | null | undefined,
): boolean {
  const p = (binaryPath || "").trim();
  if (!p) return false;
  if (/prism/i.test(p)) return true;
  try {
    const real = fs.realpathSync(p);
    if (/prism/i.test(real)) return true;
  } catch {
    /* ignore */
  }
  return false;
}

/**
 * True when ExactPath may load Prism-private ggml 142/143 (PQ2_0 / PTQ1_0).
 * Stock LMS / upstream ExactPath cannot. Override: YSR_ALLOW_PRISM_PACKING=1
 * (load allow only — capability probes use {@link llamaBinaryLooksLikePrismFork}).
 */
export function llamaBinarySupportsPrismPrivatePacking(
  binaryPath: string | null | undefined,
): boolean {
  if (process.env.YSR_ALLOW_PRISM_PACKING === "1") return true;
  if (process.env.YSR_ALLOW_PRISM_PACKING === "0") return false;
  const p = (binaryPath || "").trim();
  if (!p) return false;
  if (llamaBinaryLooksLikePrismFork(p)) return true;
  // User pointed YSR_LLAMA_SERVER at a custom fork — trust them for PQ packs
  const envBin = (process.env.YSR_LLAMA_SERVER || "").trim();
  if (envBin && p === envBin) return true;
  return false;
}

/**
 * Parse engine.log for fatal load errors that must not ctx-step-down.
 * Only the **latest** `--- engine start` section is considered — older PQ2
 * failures must not poison a later TinyLlama/MoE load.
 */
export function fatalEngineLoadErrorFromLog(logTail: string): string | null {
  if (!logTail) return null;
  const startMark = "--- engine start ";
  const idx = logTail.lastIndexOf(startMark);
  const slice = idx >= 0 ? logTail.slice(idx) : logTail;
  const typeMatch = slice.match(
    /invalid ggml type\s+(\d+)[^\n]*should be in\s+\[0,\s*(\d+)\)/i,
  );
  if (typeMatch) {
    const typeId = Number(typeMatch[1]);
    const packing = PRISM_PRIVATE_GGML_TYPES.get(typeId);
    if (packing) {
      return (
        `llama-server rejected ggml type ${typeId} (${packing}) — Prism-private packing. ` +
        `Stock ExactPath cannot load this GGUF. Use PrismML binaries or a Q2_0/Q1_0 file.`
      );
    }
    return (
      `llama-server rejected ggml type ${typeId} (supported range [0, ${typeMatch[2]})). ` +
      `This GGUF needs a newer/forked llama-server, or a different quant.`
    );
  }
  const archUnknown = slice.match(
    /unknown model architecture:\s*'([^']+)'/i,
  );
  if (archUnknown) {
    return (
      `llama-server does not support architecture '${archUnknown[1]}' ` +
      `(binary too old or wrong fork). Run \`ysr engine update\` or set ` +
      `YSR_ENGINE_RELEASE to the YSR engine CDN, then retry.`
    );
  }
  if (
    /failed to load model/i.test(slice) &&
    /exiting due to model loading error/i.test(slice)
  ) {
    // OOM / KV allocate failures are context-size issues — allow health
    // step-down below the agent floor. Keep true weight/binary rejects fatal.
    if (
      /out of memory|\boom\b|failed to allocate|cuda.*(oom|error)|insufficient memory|KV cache|ggml_backend.*alloc|unable to allocate/i.test(
        slice,
      )
    ) {
      return null;
    }
    return (
      "llama-server exited while loading the GGUF (see engine.log). " +
      "Not a context-size issue — fix the weights or binary, then retry."
    );
  }
  return null;
}

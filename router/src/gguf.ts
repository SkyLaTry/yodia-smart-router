/**
 * Minimal GGUF v3 reader — metadata + tensor shapes (no full dequant).
 * Used to profile EstimatePath against real layer dimensions.
 */
import fs from "node:fs";

export type GgufTensorInfo = {
  name: string;
  dims: number[];
  type: number;
  offset: bigint;
};

export type GgufMeta = {
  path: string;
  version: number;
  tensorCount: number;
  kvCount: number;
  architecture?: string;
  /** `general.name` when present — display only, never a planner key. */
  name?: string;
  contextLength?: number;
  blockCount?: number;
  embeddingLength?: number;
  /** Attention geometry — exact KV cache sizing (no 96 KiB guess). */
  headCount?: number;
  headCountKv?: number;
  keyLength?: number;
  valueLength?: number;
  /** Sliding-window attention window (`attention.sliding_window`); 0/undefined = none. */
  slidingWindow?: number;
  /**
   * SWA pattern: explicit per-layer flags (1 = SWA) when the GGUF stores an
   * array, or the scalar pattern length (llama.cpp `set_swa_pattern` with the
   * default dense-first=false convention) when it stores a number.
   */
  slidingWindowPattern?: boolean[] | number;
  /** MoE geometry — expert_count / expert_used_count from GGUF. */
  expertCount?: number;
  expertUsedCount?: number;
  feedForwardLength?: number;
  expertFeedForwardLength?: number;
  /** Jinja chat template (`tokenizer.chat_template`) when present. */
  chatTemplate?: string;
  /**
   * MTP / next-n predict layers (`*.nextn_predict_layers`).
   * >0 means the GGUF carries an in-model Multi-Token Prediction head.
   */
  nextnPredictLayers?: number;
  tensors: GgufTensorInfo[];
  bytes: number;
  /** Byte offset where the tensor data section begins. */
  dataOffset: number;
  /** GGUF data alignment (`general.alignment`, default 32). */
  alignment: number;
};

function readU32(buf: Buffer, off: number): [number, number] {
  return [buf.readUInt32LE(off), off + 4];
}
function readU64(buf: Buffer, off: number): [bigint, number] {
  return [buf.readBigUInt64LE(off), off + 8];
}
function readI32(buf: Buffer, off: number): [number, number] {
  return [buf.readInt32LE(off), off + 4];
}
function readF32(buf: Buffer, off: number): [number, number] {
  return [buf.readFloatLE(off), off + 4];
}
function readF64(buf: Buffer, off: number): [number, number] {
  return [buf.readDoubleLE(off), off + 8];
}
function readBool(buf: Buffer, off: number): [boolean, number] {
  return [buf.readUInt8(off) !== 0, off + 1];
}
function readString(buf: Buffer, off: number): [string, number] {
  const [len, o1] = readU64(buf, off);
  const n = Number(len);
  const s = buf.subarray(o1, o1 + n).toString("utf8");
  return [s, o1 + n];
}

function skipValue(buf: Buffer, off: number, typ: number): number {
  switch (typ) {
    case 0: /* UINT8 */
    case 1: /* INT8 */
      return off + 1;
    case 2: /* UINT16 */
    case 3: /* INT16 */
      return off + 2;
    case 4: /* UINT32 */
    case 5: /* INT32 */
    case 6: /* FLOAT32 */
      return off + 4;
    case 7: /* BOOL */
      return off + 1;
    case 8: /* STRING */ {
      const [, o] = readString(buf, off);
      return o;
    }
    case 9: /* ARRAY */ {
      const [at, o1] = readU32(buf, off);
      const [alen, o2] = readU64(buf, o1);
      let o = o2;
      const n = Number(alen);
      for (let i = 0; i < n; i++) o = skipValue(buf, o, at);
      return o;
    }
    case 10: /* UINT64 */
    case 11: /* INT64 */
    case 12: /* FLOAT64 */
      return off + 8;
    default:
      throw new Error(`unknown GGUF value type ${typ}`);
  }
}

function readValue(
  buf: Buffer,
  off: number,
  typ: number,
): [unknown, number] {
  switch (typ) {
    case 0:
      return [buf.readUInt8(off), off + 1];
    case 1:
      return [buf.readInt8(off), off + 1];
    case 2:
      return [buf.readUInt16LE(off), off + 2];
    case 3:
      return [buf.readInt16LE(off), off + 2];
    case 4: {
      const [v, o] = readU32(buf, off);
      return [v, o];
    }
    case 5: {
      const [v, o] = readI32(buf, off);
      return [v, o];
    }
    case 6: {
      const [v, o] = readF32(buf, off);
      return [v, o];
    }
    case 7: {
      const [v, o] = readBool(buf, off);
      return [v, o];
    }
    case 8:
      return readString(buf, off);
    case 9: {
      const [at, o1] = readU32(buf, off);
      const [alen, o2] = readU64(buf, o1);
      const arr: unknown[] = [];
      let o = o2;
      for (let i = 0; i < Number(alen); i++) {
        const [v, no] = readValue(buf, o, at);
        arr.push(v);
        o = no;
      }
      return [arr, o];
    }
    case 10: {
      const [v, o] = readU64(buf, off);
      return [Number(v), o];
    }
    case 11: {
      const [v, o] = readU64(buf, off);
      return [Number(v), o];
    }
    case 12: {
      const [v, o] = readF64(buf, off);
      return [v, o];
    }
    default:
      throw new Error(`unknown GGUF value type ${typ}`);
  }
}

/** Parse GGUF header + tensor info. Reads only the header region (≤64MiB). */
const ggufMetaCache = new Map<string, { mtimeMs: number; size: number; meta: GgufMeta }>();

export function readGgufMeta(filePath: string): GgufMeta {
  const st = fs.statSync(filePath);
  const hit = ggufMetaCache.get(filePath);
  if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size) {
    return hit.meta;
  }
  const meta = readGgufMetaUncached(filePath, st.size);
  ggufMetaCache.set(filePath, {
    mtimeMs: st.mtimeMs,
    size: st.size,
    meta,
  });
  return meta;
}

function readGgufMetaUncached(filePath: string, fileSize: number): GgufMeta {
  const maxHeader = Math.min(fileSize, 64 * 1024 * 1024);
  const fd = fs.openSync(filePath, "r");
  const buf = Buffer.alloc(maxHeader);
  try {
    fs.readSync(fd, buf, 0, maxHeader, 0);
  } finally {
    fs.closeSync(fd);
  }

  if (buf.toString("utf8", 0, 4) !== "GGUF") {
    throw new Error("not a GGUF file");
  }
  let off = 4;
  const [version, o1] = readU32(buf, off);
  off = o1;
  const [tensorCountB, o2] = readU64(buf, off);
  off = o2;
  const [kvCountB, o3] = readU64(buf, off);
  off = o3;
  const tensorCount = Number(tensorCountB);
  const kvCount = Number(kvCountB);

  const kv: Record<string, unknown> = {};
  for (let i = 0; i < kvCount; i++) {
    const [key, ok] = readString(buf, off);
    off = ok;
    const [typ, ot] = readU32(buf, off);
    off = ot;
    const [val, ov] = readValue(buf, off, typ);
    off = ov;
    kv[key] = val;
  }

  const tensors: GgufTensorInfo[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const [name, on] = readString(buf, off);
    off = on;
    const [nDims, od] = readU32(buf, off);
    off = od;
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) {
      const [dim, odim] = readU64(buf, off);
      off = odim;
      dims.push(Number(dim));
    }
    const [type, ot] = readU32(buf, off);
    off = ot;
    const [offset, oo] = readU64(buf, off);
    off = oo;
    tensors.push({ name, dims, type, offset });
  }

  /* Tensor data starts at the next alignment boundary after the info block. */
  const alignment =
    typeof kv["general.alignment"] === "number"
      ? (kv["general.alignment"] as number)
      : 32;
  const dataOffset = Math.ceil(off / alignment) * alignment;

  const arch = String(kv["general.architecture"] || "");
  const num = (suffix: string): number | undefined => {
    if (!arch) return undefined;
    const v = kv[`${arch}.${suffix}`];
    return typeof v === "number" && Number.isFinite(v) ? v : undefined;
  };

  const embeddingLength = num("embedding_length");
  const headCount = num("attention.head_count");
  const headCountKv = num("attention.head_count_kv") ?? headCount;
  /* Explicit key/value length wins; else derive head_dim = n_embd / n_head. */
  const derivedHeadDim =
    embeddingLength && headCount ? Math.floor(embeddingLength / headCount) : undefined;

  const chatTemplate =
    typeof kv["tokenizer.chat_template"] === "string"
      ? (kv["tokenizer.chat_template"] as string)
      : undefined;
  const generalName =
    typeof kv["general.name"] === "string"
      ? (kv["general.name"] as string)
      : undefined;

  let nextnPredictLayers: number | undefined = num("nextn_predict_layers");
  if (nextnPredictLayers == null) {
    for (const [k, v] of Object.entries(kv)) {
      if (
        typeof v === "number" &&
        Number.isFinite(v) &&
        v > 0 &&
        /(^|\.)nextn_predict_layers$|(^|\.)n_nextn_predict_layers$/i.test(k)
      ) {
        nextnPredictLayers = v;
        break;
      }
    }
  }

  return {
    path: filePath,
    version,
    tensorCount,
    kvCount,
    architecture: arch || undefined,
    name: generalName,
    contextLength: num("context_length"),
    blockCount: num("block_count"),
    embeddingLength,
    headCount,
    headCountKv,
    keyLength: num("attention.key_length") ?? derivedHeadDim,
    valueLength: num("attention.value_length") ?? derivedHeadDim,
    slidingWindow: num("attention.sliding_window"),
    slidingWindowPattern: (() => {
      const raw = arch ? kv[`${arch}.attention.sliding_window_pattern`] : undefined;
      if (Array.isArray(raw)) {
        return raw.map((v) => (typeof v === "boolean" ? v : Number(v) !== 0));
      }
      return typeof raw === "number" && Number.isFinite(raw) ? raw : undefined;
    })(),
    expertCount: num("expert_count"),
    expertUsedCount: num("expert_used_count"),
    feedForwardLength: num("feed_forward_length"),
    expertFeedForwardLength: num("expert_feed_forward_length"),
    chatTemplate,
    nextnPredictLayers,
    tensors,
    bytes: fileSize,
    dataOffset,
    alignment,
  };
}

/**
 * Whether the GGUF advertises a thinking / reasoning chat path.
 * Driven only by template + special tokens — never by catalog id or brand name.
 */
export function ggufLooksReasoning(meta: Pick<GgufMeta, "chatTemplate">): boolean {
  const t = meta.chatTemplate || "";
  if (!t) return false;
  return (
    /enable_thinking|reasoning_content|<think>|<\/think>|thinking_mode/i.test(
      t,
    ) || /\{%\s*if\s+.*thinking/i.test(t)
  );
}

/**
 * GLM-4.7 / Flint-style tool chat path (XML tool_call + arg_key + observation).
 * Geometry/template only — never catalog id. ExactPath uses --jinja + deepseek
 * extract for this family (vLLM's glm47 parsers map to the same stack here).
 */
export function ggufLooksGlm47StyleTools(
  meta: Pick<GgufMeta, "chatTemplate" | "architecture"> & { path?: string | null },
): boolean {
  const arch = (meta.architecture || "").toLowerCase();
  const p = (meta.path || "").toLowerCase();
  if (arch.includes("flint") || /(?:^|[/\\_.-])flint(?:[/\\_.-]|$)/i.test(p)) {
    return true;
  }
  const t = meta.chatTemplate || "";
  if (!t) return false;
  const hasToolCall = /<tool_call>/i.test(t);
  const hasArgKey = /<arg_key>/i.test(t);
  const hasObs =
    /<\|observation\|>/i.test(t) || /<tool_response>/i.test(t);
  return hasToolCall && hasArgKey && hasObs;
}

/** Weight-like 2D tensors suitable for EstimatePath profiling. */
export function pickMatmulTensors(
  meta: GgufMeta,
  limit = 12,
): Array<{ name: string; rows: number; cols: number }> {
  const out: Array<{ name: string; rows: number; cols: number }> = [];
  for (const t of meta.tensors) {
    if (t.dims.length !== 2) continue;
    const [a, b] = t.dims;
    if (!a || !b || a < 8 || b < 8) continue;
    if (!/weight|attn|ffn|w1|w2|w3|q_proj|k_proj|v_proj|o_proj|gate|up|down/i.test(t.name)) {
      continue;
    }
    /* GGUF dims are often [cols, rows] for ggml — treat larger as cols */
    const rows = Math.min(a, b);
    const cols = Math.max(a, b);
    if (rows > 4096 || cols > 16384) continue;
    out.push({ name: t.name, rows, cols });
    if (out.length >= limit) break;
  }
  return out;
}

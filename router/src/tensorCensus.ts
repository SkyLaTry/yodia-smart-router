/**
 * Tensor census: what every weight costs, and how much of it is actually read.
 *
 * Layer-count offload (`-ngl N`) treats all bytes as equal. They are not. A
 * decode step reads different fractions of different tensors:
 *
 *   token embeddings  one row per token — a gather, effectively free
 *   routed experts    only `expert_used` of `expert_count` fire
 *   everything else   read in full, once per token
 *
 * Ranking tensors by this *read amplification* rather than by layer index is
 * what lets the planner spend VRAM on the bytes that actually cost time. The
 * classification is derived from GGUF tensor names and shapes, so it applies to
 * any architecture without an allowlist.
 */
import type { GgufMeta, GgufTensorInfo } from "./gguf.js";

export type TensorRole =
  | "embedding"
  | "output"
  | "attention"
  | "ffn_dense"
  | "expert"
  | "router"
  | "recurrent"
  | "norm"
  | "other";

export type TensorEntry = {
  name: string;
  role: TensorRole;
  bytes: number;
  /** Layer index, or null for model-level tensors. */
  layer: number | null;
  /**
   * Fraction of this tensor's bytes read during one decode step. Multiplying by
   * `bytes` gives the per-token traffic the tensor contributes.
   */
  amplification: number;
  /** Absolute file offset of this tensor's data, when known. */
  fileOffset?: number;
};

export type Census = {
  tensors: TensorEntry[];
  totalBytes: number;
  /** Bytes actually streamed for one decode token across all tensors. */
  perTokenBytes: number;
  byRole: Record<TensorRole, { bytes: number; perToken: number; count: number }>;
};

/** ggml type → bits per element, including quantized block overhead. */
const GGML_TYPE_BITS: Record<number, number> = {
  0: 32, 1: 16, 2: 4.5, 3: 5, 6: 5.5, 7: 6, 8: 8.5, 9: 8.5,
  10: 2.625, 11: 3.4375, 12: 4.5, 13: 5.5, 14: 6.5625, 15: 8.5,
  16: 2.0625, 17: 2.3125, 18: 3.0625, 19: 1.5625, 20: 4.5,
  21: 3.4375, 22: 2.5, 23: 4.25, 24: 8, 25: 16, 26: 16, 27: 16,
  28: 4.25, 29: 4.5, 30: 1.75, 31: 4.5, 34: 5.5, 36: 4.5, 39: 2.0,
  41: 1.5,
};

export function tensorBytes(t: GgufTensorInfo): number {
  const elems = t.dims.reduce((a, b) => a * (b || 1), 1);
  const bits = GGML_TYPE_BITS[t.type] ?? 4.5;
  return Math.ceil((elems * bits) / 8);
}

/**
 * Exact on-disk size of every tensor, taken from the gaps between consecutive
 * data offsets.
 *
 * GGUF stores tensor data contiguously in offset order, so the deltas are the
 * true sizes including any block padding. This needs no bits-per-type table and
 * therefore stays correct for quantization formats that did not exist when this
 * code was written — which a bits table silently gets wrong by ~33%.
 */
export function exactTensorBytes(meta: GgufMeta): Map<string, number> {
  const out = new Map<string, number>();
  const ordered = [...meta.tensors].sort((a, b) =>
    a.offset < b.offset ? -1 : a.offset > b.offset ? 1 : 0,
  );
  const dataBytes = Math.max(0, meta.bytes - meta.dataOffset);
  for (let i = 0; i < ordered.length; i++) {
    const cur = ordered[i]!;
    const start = Number(cur.offset);
    const end = i + 1 < ordered.length ? Number(ordered[i + 1]!.offset) : dataBytes;
    const size = end - start;
    out.set(cur.name, size > 0 ? size : tensorBytes(cur));
  }
  return out;
}

function layerOf(name: string): number | null {
  const m = /^blk\.(\d+)\./.exec(name);
  return m ? Number(m[1]) : null;
}

export function classifyTensor(name: string): TensorRole {
  const leaf = name.replace(/^blk\.\d+\./, "");
  if (/^token_embd/.test(name)) return "embedding";
  if (/^output\.weight$/.test(name)) return "output";
  if (/norm/i.test(leaf)) return "norm";
  /* Routed expert FFN blocks are stored as stacked `_exps` tensors. */
  if (/_exps(\.|$)/.test(leaf) || /experts?\./i.test(leaf)) return "expert";
  /* The router/gate projection selects experts; it is small and always read. */
  if (/ffn_gate_inp/.test(leaf) || /router/i.test(leaf)) return "router";
  if (/^ssm_/.test(leaf) || /mamba|conv1d/i.test(leaf)) return "recurrent";
  if (/^attn_/.test(leaf)) return "attention";
  if (/^ffn_/.test(leaf)) return "ffn_dense";
  return "other";
}

/**
 * Per-token read fraction for a role.
 *
 * `vocabRows` and the MoE ratio are the only architecture-dependent inputs, and
 * both come from the file rather than a model whitelist.
 */
function amplificationFor(
  role: TensorRole,
  opts: { vocabRows: number; expertUsed: number; expertCount: number },
): number {
  switch (role) {
    case "embedding":
      /* A gather of one row per token. Negligible, but never exactly zero. */
      return opts.vocabRows > 0 ? 1 / opts.vocabRows : 0;
    case "expert":
      return opts.expertCount > 0
        ? Math.min(1, opts.expertUsed / opts.expertCount)
        : 1;
    default:
      return 1;
  }
}

export function buildCensus(meta: GgufMeta): Census {
  const embd = meta.tensors.find((t) => /^token_embd/.test(t.name));
  const vocabRows = embd ? Math.max(...embd.dims) : 0;
  const expertCount = meta.expertCount || 0;
  const expertUsed = meta.expertUsedCount || 0;

  const exact = exactTensorBytes(meta);
  const tensors: TensorEntry[] = meta.tensors.map((t) => {
    const role = classifyTensor(t.name);
    return {
      name: t.name,
      role,
      bytes: exact.get(t.name) ?? tensorBytes(t),
      layer: layerOf(t.name),
      amplification: amplificationFor(role, { vocabRows, expertUsed, expertCount }),
      fileOffset: meta.dataOffset + Number(t.offset),
    };
  });

  const byRole = {} as Census["byRole"];
  const roles: TensorRole[] = [
    "embedding", "output", "attention", "ffn_dense",
    "expert", "router", "recurrent", "norm", "other",
  ];
  for (const r of roles) byRole[r] = { bytes: 0, perToken: 0, count: 0 };

  let totalBytes = 0;
  let perTokenBytes = 0;
  for (const t of tensors) {
    const pt = t.bytes * t.amplification;
    totalBytes += t.bytes;
    perTokenBytes += pt;
    byRole[t.role].bytes += t.bytes;
    byRole[t.role].perToken += pt;
    byRole[t.role].count += 1;
  }

  return { tensors, totalBytes, perTokenBytes, byRole };
}

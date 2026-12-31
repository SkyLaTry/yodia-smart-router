/**
 * TS mirror of C DecDEC Residual ExactPath (for unit tests / research benches).
 * See engine/include/yodia_engine/decdec.h
 */
export type DecdecPack = {
  rows: number;
  cols: number;
  bits: number;
  scale: number;
  Wq: Int8Array;
  R: Float32Array;
};

export function decdecPackBuild(
  W: Float32Array,
  rows: number,
  cols: number,
  bits = 8,
): DecdecPack {
  let scale = 0;
  for (let i = 0; i < W.length; i++) scale = Math.max(scale, Math.abs(W[i]!));
  if (scale < 1e-12) scale = 1;
  const qmax = bits === 4 ? 7 : 127;
  const Wq = new Int8Array(rows * cols);
  const R = new Float32Array(rows * cols);
  for (let i = 0; i < W.length; i++) {
    let q = Math.round((W[i]! / scale) * qmax);
    if (q > qmax) q = qmax;
    if (q < -qmax) q = -qmax;
    Wq[i] = q;
    const deq = (q / qmax) * scale;
    R[i] = W[i]! - deq;
  }
  return { rows, cols, bits, scale, Wq, R };
}

function topK(x: Float32Array, k: number): number[] {
  const cols = x.length;
  k = Math.min(Math.max(1, k), cols);
  const idx: number[] = [];
  for (let t = 0; t < k; t++) {
    let best = 0;
    let bv = -1;
    for (let j = 0; j < cols; j++) {
      if (idx.includes(j)) continue;
      const a = Math.abs(x[j]!);
      if (a > bv) {
        bv = a;
        best = j;
      }
    }
    idx.push(best);
  }
  return idx;
}

function relErr(a: Float32Array, b: Float32Array): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i]! - b[i]!;
    num += d * d;
    den += b[i]! * b[i]!;
  }
  return Math.sqrt(num) / (Math.sqrt(den) + 1e-12);
}

export function decdecMatmul(
  pack: DecdecPack,
  x: Float32Array,
  opts?: { topK?: number; maxRel?: number },
): { y: Float32Array; relErr: number; colsFetched: number } {
  const qmax = pack.bits === 4 ? 7 : 127;
  const s = pack.scale / qmax;
  const y0 = new Float32Array(pack.rows);
  for (let i = 0; i < pack.rows; i++) {
    let sum = 0;
    for (let j = 0; j < pack.cols; j++)
      sum += pack.Wq[i * pack.cols + j]! * s * x[j]!;
    y0[i] = sum;
  }
  const k = opts?.topK ?? Math.max(4, Math.floor(Math.sqrt(pack.cols)));
  const idx = topK(x, k);
  const y = new Float32Array(pack.rows);
  for (let i = 0; i < pack.rows; i++) {
    let sum = y0[i]!;
    for (const j of idx) sum += pack.R[i * pack.cols + j]! * x[j]!;
    y[i] = sum;
  }
  const yExact = new Float32Array(pack.rows);
  for (let i = 0; i < pack.rows; i++) {
    let sum = 0;
    for (let j = 0; j < pack.cols; j++) {
      const deq = (pack.Wq[i * pack.cols + j]! / qmax) * pack.scale;
      sum += (deq + pack.R[i * pack.cols + j]!) * x[j]!;
    }
    yExact[i] = sum;
  }
  const err = relErr(y, yExact);
  const maxRel = opts?.maxRel ?? 0.05;
  if (err > maxRel) return { y: yExact, relErr: 0, colsFetched: pack.cols };
  return { y, relErr: err, colsFetched: k };
}

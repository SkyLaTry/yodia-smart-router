/**
 * How much of a quantized GGUF is recoverable by lossless coding?
 *
 * Decode is bandwidth-bound with idle arithmetic units, so trading cycles for
 * bytes is free in principle — the 8-bit-era bargain. This measures whether
 * there are any bytes to trade for. The answer on K-quants is "almost none",
 * and that negative result is what redirects effort to bit *allocation*
 * (which tensors deserve more bits) rather than bit *coding*.
 *
 * Usage: bun scripts/weight-entropy.ts <model.gguf>
 */
import fs from "node:fs";
import { readGgufMeta } from "../router/src/gguf.js";

const GGML_TYPE_Q4_K = 12;
/** Q4_K superblock: 2 B d, 2 B dmin, 12 B packed scales, 128 B quants. */
const BLOCK_BYTES = 144;
const WEIGHTS_PER_BLOCK = 256;
const MAX_BLOCKS = 200_000;

function entropy(counts: Float64Array): number {
  let total = 0;
  for (const c of counts) total += c;
  if (!total) return 0;
  let h = 0;
  for (const c of counts) {
    if (c > 0) h -= (c / total) * Math.log2(c / total);
  }
  return h;
}

/** H(X | prev) over a 16-symbol alphabet from a flattened 16x16 joint count. */
function conditionalEntropy(joint: Float64Array): number {
  let total = 0;
  for (const c of joint) total += c;
  if (!total) return 0;
  let h = 0;
  for (let a = 0; a < 16; a++) {
    let row = 0;
    for (let b = 0; b < 16; b++) row += joint[a * 16 + b]!;
    if (!row) continue;
    for (let b = 0; b < 16; b++) {
      const c = joint[a * 16 + b]!;
      if (c > 0) h -= (c / total) * Math.log2(c / row);
    }
  }
  return h;
}

/**
 * Q4_K stores weights 0-31 of each 64-weight group as the low nibbles of
 * q[0..31] and weights 32-63 as the high nibbles of the same bytes. Walking the
 * byte stream therefore pairs weights that are 32 apart, which understates
 * neighbour correlation; this returns them in true matrix order.
 */
function deinterleave(buf: Buffer, blocks: number): Uint8Array {
  const out = new Uint8Array(blocks * WEIGHTS_PER_BLOCK);
  let k = 0;
  for (let b = 0; b < blocks; b++) {
    const qs = b * BLOCK_BYTES + 16;
    for (let g = 0; g < 4; g++) {
      const base = qs + g * 32;
      for (let l = 0; l < 32; l++) out[k++] = buf[base + l]! & 0x0f;
      for (let l = 0; l < 32; l++) out[k++] = buf[base + l]! >> 4;
    }
  }
  return out;
}

function main(): void {
  const path = process.argv[2];
  if (!path) {
    console.error("Usage: bun scripts/weight-entropy.ts <model.gguf>");
    process.exit(1);
  }

  const meta = readGgufMeta(path);
  const candidates = meta.tensors.filter((t) => t.type === GGML_TYPE_Q4_K);
  if (!candidates.length) {
    console.error("no Q4_K tensor in this file - only Q4_K layout is decoded");
    process.exit(1);
  }
  const target = candidates.find((t) => /ffn_up/.test(t.name)) ?? candidates[0]!;

  const nWeights = target.dims.reduce((a, b) => a * b, 1);
  const blocks = Math.min(nWeights / WEIGHTS_PER_BLOCK, MAX_BLOCKS);
  const bytes = blocks * BLOCK_BYTES;

  const fd = fs.openSync(path, "r");
  const buf = Buffer.allocUnsafe(bytes);
  fs.readSync(fd, buf, 0, bytes, meta.dataOffset + Number(target.offset));
  fs.closeSync(fd);

  const w = deinterleave(buf, blocks);

  const single = new Float64Array(16);
  const joint = new Float64Array(256);
  for (let i = 0; i < w.length; i++) {
    single[w[i]!] = single[w[i]!]! + 1;
    if (i > 0) {
      const idx = w[i - 1]! * 16 + w[i]!;
      joint[idx] = joint[idx]! + 1;
    }
  }

  const scales = new Float64Array(256);
  const dBits = new Float64Array(65536);
  for (let b = 0; b < blocks; b++) {
    const o = b * BLOCK_BYTES;
    for (const v of [buf.readUInt16LE(o), buf.readUInt16LE(o + 2)]) {
      dBits[v] = dBits[v]! + 1;
    }
    for (let i = 0; i < 12; i++) {
      const v = buf[o + 4 + i]!;
      scales[v] = scales[v]! + 1;
    }
  }

  const h = entropy(single);
  const hCond = conditionalEntropy(joint);
  const hScales = entropy(scales);
  const hD = entropy(dBits);

  console.log(`${path.split("/").pop()}  ${target.name}`);
  console.log(`${w.length.toLocaleString()} weights de-interleaved\n`);
  console.log(`  H(X)        ${h.toFixed(4)} bits   (stored 4.0000)`);
  console.log(`  H(X|prev)   ${hCond.toFixed(4)} bits`);
  console.log(`  mutual info ${(h - hCond).toFixed(5)} bits`);
  console.log(`  scales      ${hScales.toFixed(4)} of 8 bits`);
  console.log(`  d/dmin      ${hD.toFixed(4)} of 16 bits`);

  const idealBits = (h / 4) * 128 * 8 + (hScales / 8) * 96 + (hD / 16) * 32;
  console.log(
    `\n  whole block ${(idealBits / 8).toFixed(1)} of ${BLOCK_BYTES} bytes ` +
      `-> ${((1 - idealBits / (BLOCK_BYTES * 8)) * 100).toFixed(2)}% ideal saving`,
  );
  console.log("  (ideal = Shannon bound, before any decode cost)");
}

main();

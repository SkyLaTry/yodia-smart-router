/**
 * Multi-Token Prediction (MTP) detection for ExactPath.
 *
 * Pythagoras (pithagoras / local-ai-configs) enables MTP on the whole
 * llama-server process (`spec-type = draft-mtp`), not only during tool
 * calls. Tool JSON just accepts drafts at a higher rate — that is why
 * agentic turns feel faster. Mirror that always-on launch policy here.
 */
import fs from "node:fs";
import path from "node:path";
import { readGgufMeta, type GgufMeta } from "./gguf.js";

/** Filename / path hint that this GGUF is an MTP build or MTP head. */
export function pathLooksMtp(ggufPath: string): boolean {
  const base = path.basename(ggufPath || "").toLowerCase();
  if (!base) return false;
  // `…-mtp.gguf`, `…_mtp_….gguf`, `mtp-gemma-….gguf`, folder `/MTP/…`
  if (/(?:^|[._-])mtp(?:[._-]|$)/i.test(base)) return true;
  const parent = path.basename(path.dirname(ggufPath || "")).toLowerCase();
  return parent === "mtp";
}

/** GGUF advertises an in-file MTP / next-n head (Qwen3.6 style). */
export function ggufHasInModelMtp(
  meta: Pick<GgufMeta, "tensors" | "nextnPredictLayers" | "path">,
): boolean {
  if ((meta.nextnPredictLayers || 0) > 0) return true;
  for (const t of meta.tensors || []) {
    const n = (t.name || "").toLowerCase();
    if (n.startsWith("mtp.") || n.includes(".mtp.") || /^blk\.mtp/i.test(n)) {
      return true;
    }
  }
  return pathLooksMtp(meta.path || "");
}

/**
 * Gemma-style separate MTP head next to the main GGUF
 * (`mtp-*.gguf`, `*-MTP*.gguf`, or `MTP/*.gguf`).
 */
export function findSiblingMtpDraft(targetPath: string): string | null {
  const dir = path.dirname(targetPath);
  if (!dir || !fs.existsSync(dir)) return null;
  const stem = path
    .basename(targetPath)
    .replace(/\.gguf$/i, "")
    .replace(/-(Q\d[\w.]*|IQ[\w.]*|TQ[\w.]*|BF16|F16|UD-[\w.]+)$/i, "");
  const candidates: string[] = [];
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!/\.gguf$/i.test(f)) continue;
      const full = path.join(dir, f);
      if (full === targetPath) continue;
      if (pathLooksMtp(full)) candidates.push(full);
    }
    const mtpDir = path.join(dir, "MTP");
    if (fs.existsSync(mtpDir) && fs.statSync(mtpDir).isDirectory()) {
      for (const f of fs.readdirSync(mtpDir)) {
        if (/\.gguf$/i.test(f)) candidates.push(path.join(mtpDir, f));
      }
    }
  } catch {
    return null;
  }
  if (!candidates.length) return null;
  const prefer = candidates.find((p) =>
    path
      .basename(p)
      .toLowerCase()
      .includes(stem.slice(0, Math.min(stem.length, 12)).toLowerCase()),
  );
  return prefer || candidates[0]!;
}

export type MtpPlan = {
  /** Enable `--spec-type draft-mtp`. */
  enable: boolean;
  /** Optional separate MTP head (`-md`). */
  draftPath: string | null;
  /** In-model MTP (no `-md` required). */
  inModel: boolean;
};

/**
 * Decide MTP launch for a target GGUF. Honors `YSR_MTP=0` to disable.
 * Does not require reading the whole file when the filename already says MTP.
 */
export function planMtpForTarget(targetPath: string): MtpPlan {
  if (process.env.YSR_MTP === "0" || process.env.YSR_MTP === "off") {
    return { enable: false, draftPath: null, inModel: false };
  }
  const sibling = findSiblingMtpDraft(targetPath);
  let inModel = pathLooksMtp(targetPath);
  if (!inModel) {
    try {
      const meta = readGgufMeta(targetPath);
      inModel = ggufHasInModelMtp(meta);
    } catch {
      /* filename-only fallback */
    }
  }
  if (inModel) {
    return { enable: true, draftPath: null, inModel: true };
  }
  if (sibling) {
    return { enable: true, draftPath: sibling, inModel: false };
  }
  return { enable: false, draftPath: null, inModel: false };
}

/**
 * Draft-model resolution for speculative decoding (any architecture).
 * Prefer DSpark sidecar → same-arch catalog draft; never auto-pick a
 * cross-family TinyLlama.
 */
import fs from "node:fs";
import path from "node:path";
import { findCatalogModel, readCatalog, type CatalogModel } from "./catalog.js";
import { draftCompatible, ggufArchitecture } from "./modelArch.js";
import { planMtpForTarget } from "./mtpDetect.js";

export type DraftPick = {
  path: string;
  id: string;
  source:
    | "env"
    | "catalog_role"
    | "auto_same_arch"
    | "dspark_sidecar"
    | "mtp_sidecar"
    | "none";
  architecture?: string;
  /** True when the draft is a DSpark / DeepSpec block drafter. */
  dspark?: boolean;
  /** True when the draft is a separate MTP head (Gemma-style). */
  mtp?: boolean;
};

/** Filename / arch hint for DSpark speculative packs (model-agnostic). */
export function isDsparkDraft(draftPath: string): boolean {
  const base = path.basename(draftPath || "");
  if (/dspark/i.test(base)) return true;
  const arch = ggufArchitecture(draftPath).toLowerCase();
  return arch.includes("dspark") || arch.includes("deepspec");
}

/**
 * Look for `*dspark*.gguf` next to the target (HF / LMS layout).
 * Target-specific; caller still loads via draft-dspark.
 */
export function findDsparkSidecar(targetPath: string): string | null {
  const dir = path.dirname(targetPath);
  if (!dir || !fs.existsSync(dir)) return null;
  let files: string[] = [];
  try {
    files = fs
      .readdirSync(dir)
      .filter((f) => /\.gguf$/i.test(f) && /dspark/i.test(f));
  } catch {
    return null;
  }
  if (!files.length) return null;
  const stem = path
    .basename(targetPath)
    .replace(/\.gguf$/i, "")
    .replace(/-(Q\d[\w.]*|IQ[\w.]*|TQ[\w.]*|BF16|F16)$/i, "");
  const prefer = files.find((f) =>
    f.toLowerCase().includes(stem.slice(0, Math.min(stem.length, 16)).toLowerCase()),
  );
  return path.join(dir, prefer || files[0]!);
}

function pickCompatible(
  targetPath: string,
  rows: CatalogModel[],
): CatalogModel | null {
  const resolvedTarget = path.resolve(targetPath);
  const same = rows.filter(
    (m) =>
      fs.existsSync(m.path) &&
      path.resolve(m.path) !== resolvedTarget &&
      draftCompatible(targetPath, m.path),
  );
  if (!same.length) return null;
  same.sort((a, b) => (a.bytes || 0) - (b.bytes || 0));
  return same[0] || null;
}

export function resolveDraftModel(target?: CatalogModel | null): DraftPick {
  const envPath = (process.env.YSR_DRAFT_GGUF || "").trim();
  if (envPath && fs.existsSync(envPath)) {
    if (target?.path && !draftCompatible(target.path, envPath)) {
      /* Env override still honored but marked — caller may refuse */
      return {
        path: envPath,
        id: "env-draft",
        source: "env",
        architecture: ggufArchitecture(envPath),
      };
    }
    return {
      path: envPath,
      id: "env-draft",
      source: "env",
      architecture: ggufArchitecture(envPath),
    };
  }

  const envId = (process.env.YSR_DRAFT_MODEL_ID || "").trim();
  if (envId) {
    const m = findCatalogModel(envId);
    if (m && fs.existsSync(m.path)) {
      return {
        path: m.path,
        id: m.id,
        source: "catalog_role",
        architecture: ggufArchitecture(m.path),
      };
    }
  }

  const cat = readCatalog();
  const targetPath = target?.path || "";

  /* Never use the target weights as their own draft (pull-smoke marks
   * TinyLlama role=draft — loading it as the main model must not -md itself). */
  const roleDrafts = cat.models.filter(
    (m) =>
      m.role === "draft" &&
      fs.existsSync(m.path) &&
      (!target || m.id !== target.id) &&
      (!targetPath || path.resolve(m.path) !== path.resolve(targetPath)),
  );
  if (targetPath) {
    const matched = pickCompatible(targetPath, roleDrafts);
    if (matched) {
      return {
        path: matched.path,
        id: matched.id,
        source: "catalog_role",
        architecture: ggufArchitecture(matched.path),
      };
    }
  } else if (roleDrafts.length) {
    roleDrafts.sort((a, b) => (a.bytes || 0) - (b.bytes || 0));
    const d = roleDrafts[0]!;
    return {
      path: d.path,
      id: d.id,
      source: "catalog_role",
      architecture: ggufArchitecture(d.path),
    };
  }

  if (!target || !targetPath) return { path: "", id: "", source: "none" };

  // In-model MTP (Qwen): no -md. Sibling MTP head (Gemma): before DSpark.
  const mtp = planMtpForTarget(targetPath);
  if (mtp.inModel) {
    return { path: "", id: "", source: "none" };
  }
  if (mtp.draftPath && mtp.draftPath !== targetPath) {
    return {
      path: mtp.draftPath,
      id: path.basename(mtp.draftPath).replace(/\.gguf$/i, ""),
      source: "mtp_sidecar",
      architecture: ggufArchitecture(mtp.draftPath) || "mtp",
      mtp: true,
    };
  }

  const sidecar = findDsparkSidecar(targetPath);
  if (sidecar && sidecar !== targetPath) {
    return {
      path: sidecar,
      id: path.basename(sidecar).replace(/\.gguf$/i, ""),
      source: "dspark_sidecar",
      architecture: ggufArchitecture(sidecar) || "dspark",
      dspark: true,
    };
  }

  const targetBytes = target.bytes || 0;
  const candidates = cat.models.filter(
    (m) =>
      m.id !== target.id &&
      fs.existsSync(m.path) &&
      (m.bytes || 0) > 0 &&
      (m.bytes || 0) < targetBytes * 0.35 &&
      (m.bytes || 0) < 2 * 1024 ** 3 &&
      draftCompatible(targetPath, m.path),
  );
  candidates.sort((a, b) => (a.bytes || 0) - (b.bytes || 0));
  if (candidates.length) {
    const d = candidates[0]!;
    return {
      path: d.path,
      id: d.id,
      source: "auto_same_arch",
      architecture: ggufArchitecture(d.path),
    };
  }
  return { path: "", id: "", source: "none" };
}

/** Profiles documenting known draft pairings (docs + CLI). */
export const DRAFT_PROFILES: Array<{
  name: string;
  targetHint: string;
  draftHint: string;
  notes: string;
}> = [
  {
    name: "dspark-sidecar",
    targetHint: "any GGUF with a colocated *dspark*.gguf",
    draftHint: "same directory *dspark* pack",
    notes: "Auto-wired as --spec-type draft-dspark --spec-draft-n-max 4",
  },
  {
    name: "same-arch-draft",
    targetHint: "any GGUF (llama / qwen / mistral / gemma / …)",
    draftHint: "smaller same general.architecture GGUF",
    notes: "Auto-picked by architecture; cross-family drafts are skipped",
  },
  {
    name: "env-override",
    targetHint: "any",
    draftHint: "YSR_DRAFT_GGUF path",
    notes: "Still subject to draftCompatible when attaching -md",
  },
];

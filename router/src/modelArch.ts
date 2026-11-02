import fs from "node:fs";
import path from "node:path";
import { readGgufMeta } from "./gguf.js";

/** Normalize llama.cpp / GGUF arch strings into compatibility families. */
export function normalizeArchFamily(arch: string | undefined | null): string {
  const raw = (arch || "").toLowerCase().trim();
  if (!raw) return "";
  const a = raw.replace(/[^a-z0-9]+/g, "");
  if (!a) return "";
  /*
   * Collapse known lineage aliases so same-family drafts match. Unknown
   * architectures keep their own normalized token — never map by marketing
   * name of a finetune unless it is a documented alias of an upstream arch.
   */
  if (a.includes("mixtral") || a.includes("mistral")) return "mistral";
  if (a.includes("qwen")) return "qwen";
  /* Bonsai is a Qwen-family finetune; filename fallback only when meta missing. */
  if (a.includes("bonsai")) return "qwen";
  if (a.includes("tinyllama") || a.includes("llama")) return "llama";
  if (a.includes("gemma")) return "gemma";
  if (a.includes("phi")) return "phi";
  if (a.includes("deepseek")) return "deepseek";
  if (a.includes("chatglm") || a.includes("glm")) return "glm";
  if (a.includes("falcon")) return "falcon";
  if (a.includes("rwkv")) return "rwkv";
  if (a.includes("mamba") || a.includes("jamba")) return "mamba";
  if (a.includes("commandr") || a.includes("cohere")) return "cohere";
  if (a.includes("internlm")) return "internlm";
  if (a.includes("stablelm")) return "stablelm";
  if (a.includes("ornith") || a.includes("orchid")) return "ornith";
  if (a.includes("olmoe") || a.includes("olmo")) return "olmo";
  if (a.includes("granite")) return "granite";
  if (a.includes("exaone")) return "exaone";
  if (a.includes("arctic")) return "arctic";
  if (a.includes("dbrx")) return "dbrx";
  if (a.includes("nemotron")) return "nemotron";
  if (a.startsWith("yi") || a.includes("01yi")) return "yi";
  /* Unknown GGUF arch: identity — draftCompatible requires exact match. */
  return a;
}

const archCache = new Map<string, string>();

export function ggufArchitecture(ggufPath: string): string {
  const p = ggufPath.trim();
  if (!p || !fs.existsSync(p)) return "";
  const hit = archCache.get(p);
  if (hit !== undefined) return hit;
  try {
    const meta = readGgufMeta(p);
    const fam = normalizeArchFamily(meta.architecture);
    archCache.set(p, fam);
    return fam;
  } catch {
    archCache.set(p, "");
    return "";
  }
}

/**
 * Draft is safe for speculative decode only when architectures match.
 * Prefer GGUF meta; else derive family from basename (model-agnostic).
 */
export function draftCompatible(targetPath: string, draftPath: string): boolean {
  /* DSpark / DeepSpec / MTP sidecars are trained against one target; arch
   * strings often differ (e.g. gemma4-assistant). Filename + colocated
   * layout is the contract. */
  const draftBase = path.basename(draftPath);
  if (/dspark|deepspec|(?:^|[._-])mtp(?:[._-]|$)/i.test(draftBase)) {
    return true;
  }
  if (path.basename(path.dirname(draftPath)).toLowerCase() === "mtp") {
    return true;
  }
  const daArch = ggufArchitecture(draftPath).toLowerCase();
  if (daArch.includes("dspark") || daArch.includes("deepspec")) {
    return true;
  }
  const ta =
    ggufArchitecture(targetPath) ||
    normalizeArchFamily(path.basename(targetPath));
  const da =
    ggufArchitecture(draftPath) ||
    normalizeArchFamily(path.basename(draftPath));
  if (ta && da) return ta === da;
  return false;
}

export function clearArchCache(): void {
  archCache.clear();
}

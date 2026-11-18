/**
 * Import Ollama's on-disk models into the Engine catalog by reference.
 *
 * Ollama stores content-addressed blobs with no extension, so the filename walk
 * used for LM Studio cannot see them. Models are described by manifests:
 *
 *   ~/.ollama/models/manifests/<registry>/<ns>/<name>/<tag>   JSON
 *   ~/.ollama/models/blobs/sha256-<hex>                       payloads
 *
 * The manifest's layers carry a mediaType naming each payload's role. We locate
 * the weights layer, then confirm it by GGUF magic rather than trusting the
 * media type alone — a mislabelled or partially pulled blob otherwise enters the
 * catalog as a loadable model and fails later at launch.
 *
 * Nothing is copied: the catalog points at Ollama's blob, so a model pulled by
 * Ollama is usable by us without a second download.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { upsertCatalogModel, type CatalogModel } from "./catalog.js";
import { readGgufMeta } from "./gguf.js";

const MEDIA_MODEL = "application/vnd.ollama.image.model";
const MEDIA_PROJECTOR = "application/vnd.ollama.image.projector";

export function ollamaRoot(): string {
  return (
    process.env.YSR_OLLAMA_MODELS ||
    path.join(os.homedir(), ".ollama", "models")
  );
}

type Layer = { mediaType?: string; digest?: string; size?: number };

/** `sha256:abc...` addresses the file `blobs/sha256-abc...`. */
export function blobPathForDigest(root: string, digest: string): string {
  return path.join(root, "blobs", digest.replace(":", "-"));
}

/** True when the file begins with the GGUF magic. */
export function isGgufFile(file: string): boolean {
  let fd: number | null = null;
  try {
    fd = fs.openSync(file, "r");
    const buf = Buffer.allocUnsafe(4);
    if (fs.readSync(fd, buf, 0, 4, 0) < 4) return false;
    return buf.toString("latin1") === "GGUF";
  } catch {
    return false;
  } finally {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        /* ignore */
      }
    }
  }
}

function walkManifests(dir: string, out: string[], depth: number): void {
  if (depth < 0 || !fs.existsSync(dir)) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walkManifests(p, out, depth - 1);
    else if (e.isFile()) out.push(p);
  }
}

export type OllamaModel = {
  /** `name:tag`, matching what `ollama list` shows. */
  id: string;
  path: string;
  bytes: number;
  mmprojPath?: string;
};

/**
 * A manifest path ends with `<name>/<tag>`, and the namespace above it is only
 * interesting when it is not the default `library`.
 */
function idFromManifestPath(manifestsRoot: string, file: string): string {
  const rel = path.relative(manifestsRoot, file).split(path.sep);
  const tag = rel[rel.length - 1] ?? "latest";
  const name = rel[rel.length - 2] ?? "model";
  const ns = rel[rel.length - 3];
  const base = ns && ns !== "library" ? `${ns}/${name}` : name;
  return `${base}:${tag}`;
}

export function findOllamaModels(root = ollamaRoot()): OllamaModel[] {
  const manifestsRoot = path.join(root, "manifests");
  const files: string[] = [];
  walkManifests(manifestsRoot, files, 6);

  const out: OllamaModel[] = [];
  for (const file of files) {
    let layers: Layer[];
    try {
      const parsed = JSON.parse(fs.readFileSync(file, "utf8")) as {
        layers?: Layer[];
      };
      layers = Array.isArray(parsed.layers) ? parsed.layers : [];
    } catch {
      continue;
    }

    const weights = layers.find((l) => l.mediaType === MEDIA_MODEL && l.digest);
    if (!weights?.digest) continue;
    const blob = blobPathForDigest(root, weights.digest);
    if (!fs.existsSync(blob) || !isGgufFile(blob)) continue;

    const projector = layers.find(
      (l) => l.mediaType === MEDIA_PROJECTOR && l.digest,
    );
    const mmproj = projector?.digest
      ? blobPathForDigest(root, projector.digest)
      : undefined;

    let bytes = weights.size ?? 0;
    if (!bytes) {
      try {
        bytes = fs.statSync(blob).size;
      } catch {
        bytes = 0;
      }
    }

    out.push({
      id: idFromManifestPath(manifestsRoot, file),
      path: blob,
      bytes,
      mmprojPath: mmproj && fs.existsSync(mmproj) ? mmproj : undefined,
    });
  }
  return out;
}

export function importOllamaModels(opts?: {
  filter?: RegExp;
  root?: string;
}): CatalogModel[] {
  const added: CatalogModel[] = [];
  for (const m of findOllamaModels(opts?.root)) {
    if (opts?.filter && !opts.filter.test(m.id)) continue;

    let context_length: number | undefined;
    try {
      context_length = readGgufMeta(m.path).contextLength;
    } catch {
      /* optional */
    }

    /* Colons are legal in Ollama tags but awkward as catalog ids. */
    const id = m.id.replace(/[:/]/g, "-");
    const row: CatalogModel = {
      id,
      name: m.id,
      path: m.path,
      bytes: m.bytes,
      installed_at: new Date().toISOString(),
      context_length,
      role: "target",
      source_url: `ollama://${m.id}`,
      mmproj_path: m.mmprojPath,
      owned: false,
    };
    upsertCatalogModel(row);
    added.push(row);
  }
  return added;
}

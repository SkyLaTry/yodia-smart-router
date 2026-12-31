import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  blobPathForDigest,
  findOllamaModels,
  isGgufFile,
} from "./ollamaImport.js";

/** Minimal Ollama store: manifests naming blobs, blobs holding payloads. */
function makeStore(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "ysr-ollama-"));
  fs.mkdirSync(path.join(root, "blobs"), { recursive: true });

  const writeBlob = (digest: string, magic: string, pad: number) => {
    const buf = Buffer.alloc(pad);
    buf.write(magic, 0, "latin1");
    fs.writeFileSync(blobPathForDigest(root, digest), buf);
  };
  writeBlob("sha256:aaa", "GGUF", 4096);
  writeBlob("sha256:bbb", "GGUF", 2048);
  writeBlob("sha256:ccc", "{ni", 64); /* a params layer, not weights */

  const writeManifest = (rel: string[], layers: unknown[]) => {
    const file = path.join(root, "manifests", ...rel);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify({ layers }));
  };

  writeManifest(["registry.ollama.ai", "library", "llama3", "8b"], [
    { mediaType: "application/vnd.ollama.image.model", digest: "sha256:aaa", size: 4096 },
    { mediaType: "application/vnd.ollama.image.params", digest: "sha256:ccc" },
  ]);
  writeManifest(["registry.ollama.ai", "someone", "custom", "latest"], [
    { mediaType: "application/vnd.ollama.image.model", digest: "sha256:bbb" },
    { mediaType: "application/vnd.ollama.image.projector", digest: "sha256:aaa" },
  ]);
  /* Weights layer present but the blob was never pulled. */
  writeManifest(["registry.ollama.ai", "library", "missing", "latest"], [
    { mediaType: "application/vnd.ollama.image.model", digest: "sha256:zzz" },
  ]);
  /* Weights layer points at a non-GGUF payload. */
  writeManifest(["registry.ollama.ai", "library", "bogus", "latest"], [
    { mediaType: "application/vnd.ollama.image.model", digest: "sha256:ccc" },
  ]);

  return root;
}

test("digest maps to its blob file", () => {
  assert.equal(
    blobPathForDigest("/r", "sha256:abc"),
    path.join("/r", "blobs", "sha256-abc"),
  );
});

test("GGUF magic distinguishes weights from other layers", () => {
  const root = makeStore();
  assert.equal(isGgufFile(blobPathForDigest(root, "sha256:aaa")), true);
  assert.equal(isGgufFile(blobPathForDigest(root, "sha256:ccc")), false);
  assert.equal(isGgufFile(path.join(root, "nope")), false);
});

test("finds pulled models and drops unusable ones", () => {
  const found = findOllamaModels(makeStore());
  const ids = found.map((m) => m.id).sort();
  /* `missing` has no blob, `bogus` points at a non-GGUF layer. */
  assert.deepEqual(ids, ["llama3:8b", "someone/custom:latest"]);
});

test("default library namespace is dropped, others kept", () => {
  const found = findOllamaModels(makeStore());
  assert.ok(found.find((m) => m.id === "llama3:8b"));
  assert.ok(found.find((m) => m.id === "someone/custom:latest"));
});

test("models are referenced in place, never copied", () => {
  const root = makeStore();
  const m = findOllamaModels(root).find((x) => x.id === "llama3:8b")!;
  assert.equal(m.path, blobPathForDigest(root, "sha256:aaa"));
  assert.equal(m.bytes, 4096);
});

test("projector layer is carried as mmproj", () => {
  const root = makeStore();
  const m = findOllamaModels(root).find((x) => x.id === "someone/custom:latest")!;
  assert.equal(m.mmprojPath, blobPathForDigest(root, "sha256:aaa"));
});

test("size falls back to the blob when the manifest omits it", () => {
  const root = makeStore();
  const m = findOllamaModels(root).find((x) => x.id === "someone/custom:latest")!;
  assert.equal(m.bytes, 2048);
});

test("a missing store yields nothing rather than throwing", () => {
  assert.deepEqual(findOllamaModels("/nonexistent/ollama"), []);
});

/**
 * Chat-template compatibility helpers.
 *
 * LM Studio 0.4.28 fixed Flint by teaching the Jinja lexer `\xHH` escapes
 * (llama.cpp #30929). Older ExactPath / LMS backends still throw
 * "Unexpected escaped character: x" on templates that strip NULs with
 * `replace("\x00", "")`.
 *
 * YSR launches llama-server with `--jinja`, so the binary owns parsing.
 * When the resolved binary lacks hex-escape support we write a sanitized
 * template and pass `--chat-template-file`.
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash } from "node:crypto";

const HEX_ESCAPE_IN_TEMPLATE = /\\x[0-9a-fA-F]{2}/;
/** `| replace("\x00", "")` / single-quoted variants — safe to drop. */
const NULL_STRIP_FILTER =
  /\|\s*replace\(\s*(["'])\\x00\1\s*,\s*(["'])\2\s*\)/g;

export function chatTemplateNeedsJinjaHexEscapes(template: string): boolean {
  return HEX_ESCAPE_IN_TEMPLATE.test(template || "");
}

/**
 * Produce a template older Jinja lexers can parse.
 * - Drops null-strip filters that only exist for `\x00`
 * - Expands remaining `\xHH` to literal characters (NUL → empty)
 */
export function sanitizeJinjaHexEscapes(template: string): string {
  let out = template || "";
  if (!out) return out;
  out = out.replace(NULL_STRIP_FILTER, "");
  out = out.replace(/\\x([0-9a-fA-F]{2})/g, (_m, hex: string) => {
    const code = Number.parseInt(hex, 16);
    if (!Number.isFinite(code) || code < 0 || code > 255) return _m;
    if (code === 0) return "";
    return String.fromCharCode(code);
  });
  return out;
}

export type SanitizedTemplateFile = {
  path: string;
  sanitized: boolean;
  reason?: string;
};

/**
 * If the template needs hex escapes and the binary cannot parse them,
 * write a sanitized copy under `$YSR_HOME/tmp` and return its path.
 */
export function maybeWriteSanitizedChatTemplate(opts: {
  template: string;
  binarySupportsJinjaHex: boolean;
  cacheDir?: string;
}): SanitizedTemplateFile | null {
  const raw = opts.template || "";
  if (!raw || !chatTemplateNeedsJinjaHexEscapes(raw)) return null;
  if (opts.binarySupportsJinjaHex) return null;

  const sanitized = sanitizeJinjaHexEscapes(raw);
  if (sanitized === raw) return null;

  const dir =
    opts.cacheDir ||
    path.join(
      process.env.YSR_HOME || path.join(os.homedir(), ".yodia-smart-router"),
      "tmp",
    );
  fs.mkdirSync(dir, { recursive: true });
  const hash = createHash("sha1").update(sanitized).digest("hex").slice(0, 12);
  const outPath = path.join(dir, `chat-template-hexfix-${hash}.jinja`);
  if (!fs.existsSync(outPath)) {
    fs.writeFileSync(outPath, sanitized, "utf8");
  }
  return {
    path: outPath,
    sanitized: true,
    reason: "binary_lacks_jinja_hex_escapes",
  };
}

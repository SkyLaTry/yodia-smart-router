import type { DiscoveredModel, OnlineProvider } from "./types.js";
import { localAwareFetch, localAwareFetchStream } from "./localFetch.js";

/**
 * Align ExactPath thinking kwargs with LMS Jinja defaults.
 *
 * - GGUF reasoning templates (Bonsai/Qwen): do **not** force thinking off;
 *   merge `preserve_thinking` so tool turns keep CoT (LMS-like).
 * - Non-reasoning: force `enable_thinking: false` (safe for dumb harnesses).
 * - `YSR_ENABLE_THINKING=1` or `YSR_DISABLE_THINKING=0`: never force off.
 * - `YSR_DISABLE_THINKING=1`: always force off.
 */
export function applyExactPathThinkingKwargs(
  payload: Record<string, unknown>,
  opts?: { reasoning?: boolean },
): void {
  const envForceOn =
    process.env.YSR_ENABLE_THINKING === "1" ||
    process.env.YSR_DISABLE_THINKING === "0";
  const envForceOff = process.env.YSR_DISABLE_THINKING === "1";
  const ggufReasoning = opts?.reasoning === true;
  const existing =
    payload.chat_template_kwargs &&
    typeof payload.chat_template_kwargs === "object" &&
    !Array.isArray(payload.chat_template_kwargs)
      ? { ...(payload.chat_template_kwargs as Record<string, unknown>) }
      : {};

  if (envForceOff) {
    payload.chat_template_kwargs = { ...existing, enable_thinking: false };
    return;
  }
  if (envForceOn || ggufReasoning) {
    /* Leave client enable_thinking alone; Jinja treats undefined as ON. */
    payload.chat_template_kwargs = {
      ...existing,
      preserve_thinking:
        existing.preserve_thinking !== undefined
          ? existing.preserve_thinking
          : true,
    };
    return;
  }
  payload.chat_template_kwargs = { ...existing, enable_thinking: false };
}

export async function forwardChatCompletions(opts: {
  upstream: DiscoveredModel | { baseUrl: string; id: string };
  apiKey?: string;
  body: Record<string, unknown>;
  signal?: AbortSignal;
  /** From GGUF chat template (`resolveCatalogReasoning`) — never from filename brand. */
  reasoning?: boolean;
}): Promise<Response> {
  const url = `${opts.upstream.baseUrl.replace(/\/$/, "")}/chat/completions`;
  const modelId =
    "id" in opts.upstream ? opts.upstream.id : String(opts.body.model || "");
  const payload: Record<string, unknown> = { ...opts.body, model: modelId };
  applyExactPathThinkingKwargs(payload, { reasoning: opts.reasoning });
  const headers: Record<string, string> = {
    "content-type": "application/json",
    ...(opts.apiKey ? { authorization: `Bearer ${opts.apiKey}` } : {}),
  };
  const body = JSON.stringify(payload);
  const wantStream = Boolean(payload.stream);
  try {
    /* OpenSnitch often denies Node→127.0.0.1 while curl still works —
     * localAware* falls back so ExactPath chat is not empty. */
    if (wantStream) {
      return await localAwareFetchStream(url, {
        method: "POST",
        headers,
        body,
        signal: opts.signal,
      });
    }
    return await localAwareFetch(url, {
      method: "POST",
      headers,
      body,
      signal: opts.signal,
    });
  } catch (err) {
    const cause =
      err instanceof Error && err.cause != null
        ? ` (${err.cause instanceof Error ? err.cause.message : String(err.cause)})`
        : "";
    throw new Error(
      `Engine unreachable at ${url}${cause}. ` +
        "Start/Stop Yodia Smart Router in AI → Providers, confirm `engine status` shows running, " +
        "and if OpenSnitch is installed allow Node → 127.0.0.1 " +
        "(or rely on the router curl fallback for localhost).",
    );
  }
}

export async function forwardOnline(opts: {
  provider: OnlineProvider;
  body: Record<string, unknown>;
  signal?: AbortSignal;
}): Promise<Response> {
  /* Cloud APIs must not receive ExactPath Jinja kwargs (enable_thinking /
   * preserve_thinking) — those are LMS/llama.cpp template vars. */
  const url = `${opts.provider.baseUrl.replace(/\/$/, "")}/chat/completions`;
  const payload: Record<string, unknown> = {
    ...opts.body,
    model: opts.provider.model,
  };
  delete payload.chat_template_kwargs;
  delete payload.enable_thinking;
  delete payload.top_k; // OpenAI-compat cloud APIs do not take llama.cpp top_k
  const headers: Record<string, string> = {
    "content-type": "application/json",
    ...(opts.provider.apiKey
      ? { authorization: `Bearer ${opts.provider.apiKey}` }
      : {}),
  };
  const body = JSON.stringify(payload);
  const wantStream = Boolean(payload.stream);
  if (wantStream) {
    return await localAwareFetchStream(url, {
      method: "POST",
      headers,
      body,
      signal: opts.signal,
    });
  }
  return await localAwareFetch(url, {
    method: "POST",
    headers,
    body,
    signal: opts.signal,
  });
}

const ROLE_ONLY_RE =
  /^<\|(?:assistant|user|system|im_start|im_end|end|endoftext)\|>$/i;
const ROLE_TOKEN_RE =
  /<\|(?:user|assistant|system|im_start|im_end|end|endoftext)\|>/gi;

/** Remove role markers only — preserves leading/trailing spaces (SSE deltas). */
export function stripRoleTokens(text: string): string {
  if (!text) return "";
  if (ROLE_ONLY_RE.test(text.trim())) return "";
  return text.replace(ROLE_TOKEN_RE, "");
}

/** Strip ChatML / role-marker leakage from a complete assistant message. */
export function sanitizeRoleLeak(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return "";
  if (ROLE_ONLY_RE.test(trimmed)) return "";
  return trimmed
    .replace(ROLE_TOKEN_RE, "")
    .replace(/\s+/g, " ")
    .trim();
}

function visibleContent(
  msg: Record<string, unknown>,
  streaming = false,
): string {
  if (typeof msg.content !== "string") return "";
  return streaming ? stripRoleTokens(msg.content) : sanitizeRoleLeak(msg.content);
}

/**
 * Normalize OpenAI-compat responses from reasoning models so harnesses that
 * only read `message.content` still get usable text (architecture-agnostic).
 */
export function coalesceReasoningContent(
  msg: Record<string, unknown>,
  streaming = false,
): void {
  const content = visibleContent(msg, streaming);
  const reasoning =
    (typeof msg.reasoning_content === "string" && msg.reasoning_content) ||
    (typeof msg.reasoning === "string" && msg.reasoning) ||
    "";
  if (typeof msg.content === "string") {
    msg.content = content;
  }
  /* Streaming: keep reasoning_content separate so EVO/Hermes can emit
   * thinking_delta without also painting the same tokens as text_delta.
   * Final (non-stream) messages still coalesce for content-only clients. */
  if (!streaming && !content && reasoning) {
    msg.content = reasoning;
  }
}

export function normalizeChatCompletionJson(raw: string): string {
  try {
    const body = JSON.parse(raw) as {
      choices?: Array<{ message?: Record<string, unknown>; delta?: Record<string, unknown> }>;
    };
    for (const ch of body.choices || []) {
      if (ch.message) coalesceReasoningContent(ch.message);
    }
    return JSON.stringify(body);
  } catch {
    return raw;
  }
}

/** Transform one SSE data payload line (after "data: "). */
export function normalizeSseDataPayload(payload: string): string {
  if (!payload || payload === "[DONE]") return payload;
  try {
    const obj = JSON.parse(payload) as {
      choices?: Array<{ delta?: Record<string, unknown>; message?: Record<string, unknown> }>;
    };
    for (const ch of obj.choices || []) {
      if (ch.delta) coalesceReasoningContent(ch.delta, true);
      if (ch.message) coalesceReasoningContent(ch.message);
    }
    return JSON.stringify(obj);
  } catch {
    return payload;
  }
}

export async function pipeUpstreamResponse(
  upstreamRes: Response,
  res: import("node:http").ServerResponse,
): Promise<void> {
  const ct = upstreamRes.headers.get("content-type") || "application/json";
  const isSse = ct.includes("text/event-stream");
  res.writeHead(upstreamRes.status, { "content-type": ct });
  if (!upstreamRes.body) {
    res.end();
    return;
  }

  if (!isSse) {
    const buf = Buffer.from(await upstreamRes.arrayBuffer());
    res.end(normalizeChatCompletionJson(buf.toString("utf8")));
    return;
  }

  const reader = upstreamRes.body.getReader();
  const dec = new TextDecoder();
  let carry = "";
  const onClientClose = () => {
    reader.cancel().catch(() => undefined);
  };
  res.on("close", onClientClose);
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      carry += dec.decode(value, { stream: true });
      const parts = carry.split("\n");
      carry = parts.pop() || "";
      for (const line of parts) {
        if (line.startsWith("data: ")) {
          const data = line.slice(6);
          const norm = normalizeSseDataPayload(data.trim());
          res.write(`data: ${norm}\n`);
        } else {
          res.write(`${line}\n`);
        }
      }
    }
    if (carry) {
      if (carry.startsWith("data: ")) {
        const data = carry.slice(6);
        res.write(`data: ${normalizeSseDataPayload(data.trim())}\n`);
      } else res.write(carry);
    }
    res.end();
  } catch (err) {
    try {
      res.end();
    } catch {
      /* ignore */
    }
    throw err;
  } finally {
    res.off("close", onClientClose);
  }
}

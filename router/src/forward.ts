import type { DiscoveredModel, OnlineProvider } from "./types.js";
import { localAwareFetch, localAwareFetchStream } from "./localFetch.js";
import { salvageGlm47StyleMessage } from "./glm47Salvage.js";
import { readSpecFeedback, recordSpecTimings } from "./specFeedback.js";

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
  /** Apply ExactPath template kwargs (`enable_thinking`/`preserve_thinking`). Default true. */
  exactPath?: boolean;
}): Promise<Response> {
  const url = `${opts.upstream.baseUrl.replace(/\/$/, "")}/chat/completions`;
  const modelId =
    "id" in opts.upstream ? opts.upstream.id : String(opts.body.model || "");
  const payload: Record<string, unknown> = { ...opts.body, model: modelId };
  if (opts.exactPath !== false) {
    applyExactPathThinkingKwargs(payload, { reasoning: opts.reasoning });
  }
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

/** True when base URL hosts OpenRouter (attribution + header passthrough). */
export function isOpenRouterBaseUrl(baseUrl: string): boolean {
  try {
    const host = new URL(baseUrl).hostname.toLowerCase();
    return host === "openrouter.ai" || host.endsWith(".openrouter.ai");
  } catch {
    return /openrouter\.ai/i.test(baseUrl);
  }
}

export function openRouterAttributionHeaders(): Record<string, string> {
  const referer =
    (process.env.YSR_ONLINE_HTTP_REFERER || "").trim() ||
    "https://yodia.ai";
  const title =
    (process.env.YSR_ONLINE_APP_TITLE || "").trim() || "Yodia Smart Router";
  return {
    "HTTP-Referer": referer,
    "X-OpenRouter-Title": title,
    "X-Title": title,
  };
}

/** Upstream headers safe to mirror on the YSR client response. */
export function pickPassthroughUpstreamHeaders(
  upstream: Headers,
): Record<string, string> {
  const out: Record<string, string> = {};
  const keys = [
    "x-generation-id",
    "x-openrouter-cache-status",
    "x-openrouter-cache-age",
    "x-openrouter-cache-ttl",
    "x-openrouter-cache-source-id",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
    "retry-after",
  ];
  for (const k of keys) {
    const v = upstream.get(k);
    if (v) out[k] = v;
  }
  return out;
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
  if (isOpenRouterBaseUrl(opts.provider.baseUrl)) {
    Object.assign(headers, openRouterAttributionHeaders());
  }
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
  /^<\|(?:assistant|user|system|developer|observation|im_start|im_end|end|endoftext|begin_of_text)\|>$/i;
const ROLE_TOKEN_RE =
  /<\|(?:user|assistant|system|developer|observation|im_start|im_end|end|endoftext|begin_of_text)\|>/gi;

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

export type NormalizeOpts = {
  /** Apply glm47/Flint XML salvage (ExactPath only when GGUF needs it). */
  glm47Style?: boolean;
};

/**
 * Normalize OpenAI-compat responses from reasoning models so harnesses that
 * only read `message.content` still get usable text (architecture-agnostic).
 */
export function coalesceReasoningContent(
  msg: Record<string, unknown>,
  streaming = false,
  opts?: NormalizeOpts,
): void {
  if (opts?.glm47Style) {
    salvageGlm47StyleMessage(msg, { streaming });
  }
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
   * Final (non-stream) messages still coalesce for content-only clients.
   * Skip when tool_calls are present (OpenAI: empty content + tools). */
  const hasToolCalls =
    Array.isArray(msg.tool_calls) && (msg.tool_calls as unknown[]).length > 0;
  if (!streaming && !content && reasoning && !hasToolCalls) {
    msg.content = reasoning;
  }
}

export function normalizeChatCompletionJson(
  raw: string,
  opts?: NormalizeOpts,
): string {
  try {
    const body = JSON.parse(raw) as {
      choices?: Array<{ message?: Record<string, unknown>; delta?: Record<string, unknown> }>;
    };
    for (const ch of body.choices || []) {
      if (ch.message) coalesceReasoningContent(ch.message, false, opts);
    }
    return JSON.stringify(body);
  } catch {
    return raw;
  }
}

/** Transform one SSE data payload line (after "data: "). */
export function normalizeSseDataPayload(
  payload: string,
  opts?: NormalizeOpts,
): string {
  if (!payload || payload === "[DONE]") return payload;
  try {
    const obj = JSON.parse(payload) as {
      choices?: Array<{ delta?: Record<string, unknown>; message?: Record<string, unknown> }>;
    };
    for (const ch of obj.choices || []) {
      if (ch.delta) coalesceReasoningContent(ch.delta, true, opts);
      if (ch.message) coalesceReasoningContent(ch.message, false, opts);
    }
    return JSON.stringify(obj);
  } catch {
    return payload;
  }
}

export async function pipeUpstreamResponse(
  upstreamRes: Response,
  res: import("node:http").ServerResponse,
  extraHeaders?: Record<string, string>,
  opts?: NormalizeOpts & { passthroughUpstreamHeaders?: boolean },
): Promise<void> {
  const ct = upstreamRes.headers.get("content-type") || "application/json";
  const isSse = ct.includes("text/event-stream");
  const pass =
    opts?.passthroughUpstreamHeaders === true
      ? pickPassthroughUpstreamHeaders(upstreamRes.headers)
      : {};
  res.writeHead(upstreamRes.status, {
    "content-type": ct,
    ...pass,
    ...(extraHeaders || {}),
  });
  if (!upstreamRes.body) {
    res.end();
    return;
  }

  const normOpts: NormalizeOpts | undefined = opts?.glm47Style
    ? { glm47Style: true }
    : undefined;

  /* Persist speculative acceptance from the final llama-server timings. */
  const capture = (payload: string) => {
    const t = payload.trim();
    if (!t || t === "[DONE]") return;
    try {
      const o = JSON.parse(t) as { timings?: Record<string, unknown> };
      if (o.timings && typeof o.timings === "object") {
        const persisted = readSpecFeedback()?.width;
        recordSpecTimings(o.timings, persisted ?? (Number(process.env.YSR_NGRAM_WIDTH) || 6));
      }
    } catch {
      /* not JSON */
    }
  };

  if (!isSse) {
    const buf = Buffer.from(await upstreamRes.arrayBuffer());
    const text = buf.toString("utf8");
    capture(text);
    res.end(normalizeChatCompletionJson(text, normOpts));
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
          capture(data);
          const norm = normalizeSseDataPayload(data.trim(), normOpts);
          res.write(`data: ${norm}\n`);
        } else {
          res.write(`${line}\n`);
        }
      }
    }
    if (carry) {
      if (carry.startsWith("data: ")) {
        const data = carry.slice(6);
        capture(data);
        res.write(`data: ${normalizeSseDataPayload(data.trim(), normOpts)}\n`);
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

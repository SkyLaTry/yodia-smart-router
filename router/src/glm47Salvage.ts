/**
 * Salvage GLM-4.7 / Flint-style XML tool calls and leaked think blocks when
 * llama-server left them in message.content instead of tool_calls /
 * reasoning_content. Only apply when the loaded GGUF is glm47-style.
 */

export type SalvagedToolCall = {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
};

const TOOL_CALL_RE = /<tool_call>([\s\S]*?)<\/tool_call>/gi;
const ARG_PAIR_RE =
  /<arg_key>([\s\S]*?)<\/arg_key>\s*<arg_value>([\s\S]*?)<\/arg_value>/gi;
const THINK_RE = /<think>([\s\S]*?)<\/think>/gi;

function parseArgValue(raw: string): unknown {
  const t = raw.trim();
  if (!t) return "";
  try {
    return JSON.parse(t) as unknown;
  } catch {
    return t;
  }
}

/** Parse one or more `<tool_call>…</tool_call>` blocks into OpenAI tool_calls. */
export function parseGlm47ToolCallsFromContent(
  content: string,
): SalvagedToolCall[] {
  if (!content || !/<tool_call>/i.test(content)) return [];
  const out: SalvagedToolCall[] = [];
  let m: RegExpExecArray | null;
  const re = new RegExp(TOOL_CALL_RE.source, "gi");
  let idx = 0;
  while ((m = re.exec(content)) !== null) {
    const inner = m[1] || "";
    const nameMatch = inner.match(/^([^<\s]+)/);
    const name = (nameMatch?.[1] || "").trim();
    if (!name) continue;
    const args: Record<string, unknown> = {};
    const argRe = new RegExp(ARG_PAIR_RE.source, "gi");
    let am: RegExpExecArray | null;
    while ((am = argRe.exec(inner)) !== null) {
      const key = (am[1] || "").trim();
      if (!key) continue;
      args[key] = parseArgValue(am[2] || "");
    }
    out.push({
      id: `call_glm47_${idx++}_${name}`,
      type: "function",
      function: {
        name,
        arguments: JSON.stringify(args),
      },
    });
  }
  return out;
}

/** Peel `<think>…</think>` from content into a reasoning string. */
export function peelThinkFromContent(content: string): {
  content: string;
  reasoning: string;
} {
  if (!content || !/<think>/i.test(content)) {
    return { content, reasoning: "" };
  }
  const parts: string[] = [];
  const cleaned = content.replace(THINK_RE, (_all, body: string) => {
    const t = String(body || "").trim();
    if (t) parts.push(t);
    return "";
  });
  return {
    content: cleaned.replace(/\n{3,}/g, "\n\n").trim(),
    reasoning: parts.join("\n\n"),
  };
}

/**
 * Mutate an assistant message (or stream delta) for glm47-style salvage.
 * Streaming: only peel complete think blocks; do not invent partial tool_calls.
 */
export function salvageGlm47StyleMessage(
  msg: Record<string, unknown>,
  opts?: { streaming?: boolean },
): void {
  const streaming = opts?.streaming === true;
  if (typeof msg.content !== "string" || !msg.content) return;

  let content = msg.content;
  const hasToolCalls =
    Array.isArray(msg.tool_calls) && (msg.tool_calls as unknown[]).length > 0;
  const existingReasoning =
    (typeof msg.reasoning_content === "string" && msg.reasoning_content) ||
    (typeof msg.reasoning === "string" && msg.reasoning) ||
    "";

  if (!streaming && !hasToolCalls && /<tool_call>/i.test(content)) {
    const calls = parseGlm47ToolCallsFromContent(content);
    if (calls.length > 0) {
      msg.tool_calls = calls;
      content = content
        .replace(TOOL_CALL_RE, "")
        .replace(/\n{3,}/g, "\n\n")
        .trim();
      msg.content = content;
    }
  }

  if (!existingReasoning && /<think>/i.test(content)) {
    const peeled = peelThinkFromContent(content);
    if (peeled.reasoning) {
      msg.reasoning_content = peeled.reasoning;
      msg.content = peeled.content;
    }
  }
}

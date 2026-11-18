/**
 * Cheap local intent classifier for ysr/auto — no extra LLM call.
 */

export type IntentKind =
  | "roleplay"
  | "coding"
  | "vision"
  | "tools"
  | "general";

export type IntentResult = {
  intent: IntentKind;
  confidence: number;
  reasons: string[];
};

const CODING_RE =
  /\b(implement|refactor|typescript|javascript|python|rust|golang|compile|stack\s*trace|bugfix|unit\s*test|pull\s*request|git\s+diff|eslint|cargo|npm\s+run|def\s+\w+\(|function\s+\w+|class\s+\w+|import\s+\{|from\s+['"]|#include\b|SELECT\s+.+\s+FROM|docker\s+compose)\b/i;

const ROLEPLAY_RE =
  /\b(roleplay|role-play|rp\b|ooc\b|in[- ]character|character\s+sheet|you\s+are\s+playing|narrate|scene\s*:|动作|台詞|persona|waifu|nsfw\s*rp)\b/i;

function lastUserText(body: Record<string, unknown>): string {
  const messages = body.messages;
  if (!Array.isArray(messages)) return "";
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (!m || typeof m !== "object") continue;
    const row = m as { role?: unknown; content?: unknown };
    if (String(row.role || "").toLowerCase() !== "user") continue;
    const c = row.content;
    if (typeof c === "string") return c;
    if (Array.isArray(c)) {
      const texts: string[] = [];
      for (const part of c) {
        if (!part || typeof part !== "object") continue;
        const p = part as { type?: unknown; text?: unknown };
        if (typeof p.text === "string") texts.push(p.text);
        else if (p.type === "text" && typeof (p as { text?: string }).text === "string") {
          texts.push(String((p as { text: string }).text));
        }
      }
      return texts.join("\n");
    }
  }
  return "";
}

function hasCodeFence(text: string): boolean {
  return /```[\s\S]*?```/.test(text) || /~~~[\s\S]*?~~~/.test(text);
}

export function requestHasVisionParts(body: Record<string, unknown>): boolean {
  const messages = body.messages;
  if (!Array.isArray(messages)) return false;
  for (const m of messages) {
    if (!m || typeof m !== "object") continue;
    const c = (m as { content?: unknown }).content;
    if (!Array.isArray(c)) continue;
    for (const part of c) {
      if (!part || typeof part !== "object") continue;
      const p = part as { type?: unknown; image_url?: unknown };
      const t = typeof p.type === "string" ? p.type.toLowerCase() : "";
      if (
        t === "image_url" ||
        t === "image" ||
        t === "input_image" ||
        p.image_url != null
      ) {
        return true;
      }
    }
  }
  return false;
}

export function requestWantsTools(body: Record<string, unknown>): boolean {
  return Boolean(body.tools || body.tool_choice);
}

/**
 * Classify turn intent from chat body. Vision/tools signals win over text heuristics.
 */
export function classifyAutoIntent(body: Record<string, unknown>): IntentResult {
  const reasons: string[] = [];
  if (requestHasVisionParts(body)) {
    return { intent: "vision", confidence: 0.95, reasons: ["image_parts"] };
  }
  if (requestWantsTools(body)) {
    reasons.push("tools_payload");
  }

  const text = lastUserText(body);
  let coding = 0;
  let roleplay = 0;

  if (hasCodeFence(text)) {
    coding += 3;
    reasons.push("code_fence");
  }
  if (CODING_RE.test(text)) {
    coding += 2;
    reasons.push("coding_keywords");
  }
  if (ROLEPLAY_RE.test(text)) {
    roleplay += 3;
    reasons.push("roleplay_keywords");
  }
  /* Long narrative without code leans roleplay/general chat */
  if (text.length > 400 && coding === 0 && /["“][^"”]{20,}["”]/.test(text)) {
    roleplay += 1;
    reasons.push("quoted_dialogue");
  }

  if (coding >= 2 && coding > roleplay) {
    return {
      intent: "coding",
      confidence: Math.min(0.95, 0.55 + coding * 0.1),
      reasons,
    };
  }
  if (roleplay >= 2 && roleplay > coding) {
    return {
      intent: "roleplay",
      confidence: Math.min(0.95, 0.55 + roleplay * 0.1),
      reasons,
    };
  }
  if (reasons.includes("tools_payload") && coding >= 1) {
    return { intent: "coding", confidence: 0.7, reasons };
  }
  if (reasons.includes("tools_payload")) {
    return { intent: "tools", confidence: 0.75, reasons };
  }
  return {
    intent: "general",
    confidence: 0.4,
    reasons: reasons.length ? reasons : ["default_general"],
  };
}

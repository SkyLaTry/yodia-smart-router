/** Shared types for Smart Router. */

export type QualityMode = "verified" | "calibrated" | "turbo_research";

export type LocalStore =
  | "lm_studio"
  | "ollama"
  | "llama_cpp"
  | "turboquant"
  | "engine";

export type DiscoveredModel = {
  id: string;
  name: string;
  store: LocalStore;
  baseUrl: string;
  /** Virtual id exposed on /v1/models */
  virtualId: string;
  contextLength?: number;
  /** Absolute GGUF path when store === engine */
  localPath?: string;
};

export type OnlineProvider = {
  id: string;
  baseUrl: string;
  apiKey: string;
  model: string;
};

export type LoadPlan = {
  contextSize: number;
  nGpuLayers: number;
  gpuRatio: number;
  flashAttn: boolean;
  speculative: boolean;
  fitless: boolean;
  qualityMode: QualityMode;
};

export type ScoredCandidate = {
  model: DiscoveredModel;
  score: number;
  reasons: string[];
  plan: LoadPlan;
};

export type RouterConfig = {
  host: string;
  port: number;
  qualityMode: QualityMode;
  jobFloorCtx: number;
  onlineEnabled: boolean;
  /** Directory for HITL pending/reply files */
  hitlDir: string;
  engineCacheDir: string;
};

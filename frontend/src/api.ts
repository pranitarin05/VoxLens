const base = import.meta.env.VITE_API_BASE_URL ?? "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${base}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText} on ${path}`);
  }
  return (await response.json()) as T;
}

export const apiGet = <T>(path: string): Promise<T> => request<T>(path);
export const apiPost = <T>(path: string, body: unknown): Promise<T> =>
  request<T>(path, { method: "POST", body: JSON.stringify(body) });

export interface TrendPoint {
  bucket: string;
  label: string;
  count: number;
}
export interface TrendResponse {
  granularity: string;
  points: TrendPoint[];
}
export interface AspectCount {
  aspect: string;
  count: number;
}
export interface TopAspectsResponse {
  aspects: AspectCount[];
}
export interface Source {
  review_id: string;
  snippet: string;
  score: number;
  label: string;
  category: string;
}
export interface AskResponse {
  answer: string;
  sources: Source[];
  abstained: boolean;
  route: string;
  latency_ms: number;
  cost_usd: number;
  citations: number[];
  parse_failed: boolean;
}
export interface ComparisonRow {
  model_name: string;
  model_version: string;
  dataset: string;
  n: number;
  accuracy: number;
  macro_f1: number;
  single_p95_ms: number;
  cost_per_1k_usd: number;
}
export interface ComparisonResponse {
  rows: ComparisonRow[];
  path: string;
}
export interface DriftReport {
  id: number;
  window_start: string;
  window_end: string;
  drift_detected: boolean;
  details: Record<string, unknown>;
  report_path: string;
}
export interface DriftResponse {
  report: DriftReport | null;
}
export interface ModelInfo {
  name: string;
  version: string;
}
export interface ModelsResponse {
  models: ModelInfo[];
  production: string;
}
export interface Prediction {
  label: string;
  probabilities: Record<string, number>;
  aspects: { aspect: string; sentiment: string; span: string }[];
  latency_ms: number;
  model_name: string;
}

import type {
  Analytics,
  HourlyPoint,
  Metrics,
  ModelInfo,
  LiveWeather,
  Overview,
  Prediction,
  Road,
  RouteDefinition,
  RouteEstimate,
  TimeseriesPoint,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json" },
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = body.detail.map((d: any) => d.msg).join(", ");
    } catch {
      // Keep the status message.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<Record<string, any>>("/api/health"),
  roads: () => request<{ roads: Road[]; network: Overview }>("/api/roads"),
  corridors: () =>
    request<{ corridors: Road[]; routes: RouteDefinition[]; network: Overview }>("/api/corridors"),
  road: (roadId: string) => request<Record<string, any>>(`/api/roads/${roadId}`),
  overview: () => request<Overview>("/api/analytics/overview"),
  status: () => request<{ status: Road[] }>("/api/analytics/status"),
  hourly: (roadId = "all") =>
    request<{ road_id: string; data: HourlyPoint[] }>(`/api/analytics/hourly?road_id=${encodeURIComponent(roadId)}`),
  daily: (roadId = "all") =>
    request<{ road_id: string; data: any[] }>(`/api/analytics/daily?road_id=${encodeURIComponent(roadId)}`),
  weather: (roadId = "all") =>
    request<{ road_id: string; data: any[] }>(`/api/analytics/weather?road_id=${encodeURIComponent(roadId)}`),
  heatmap: (roadId = "all") =>
    request<{ road_id: string; data: (number | null)[][] }>(`/api/analytics/heatmap?road_id=${encodeURIComponent(roadId)}`),
  timeseries: (roadId = "all", days = 14) =>
    request<{ road_id: string; days: number; data: TimeseriesPoint[] }>(
      `/api/analytics/timeseries?road_id=${encodeURIComponent(roadId)}&days=${days}`,
    ),
  calibration: () => request<any>("/api/analytics/calibration"),
  metrics: () => request<Metrics>("/api/metrics"),
  modelInfo: () => request<ModelInfo>("/api/model-info"),
  missingness: () => request<any>("/api/missingness"),
  cleaning: () => request<any>("/api/cleaning"),
  predict: (payload: Record<string, unknown>) =>
    request<Prediction>("/api/predict", { method: "POST", body: JSON.stringify(payload) }),
  routeEstimate: (payload: Record<string, unknown>) =>
    request<RouteEstimate>("/api/routes/estimate", { method: "POST", body: JSON.stringify(payload) }),
  liveWeather: (refresh = false) =>
    request<LiveWeather>(`/api/weather/live${refresh ? "?refresh=true" : ""}`),
  rolling: () => request<Record<string, any>>("/api/metrics/rolling"),
  analytics: () => request<Analytics>("/api/analytics"),
};

export type CongestionLevel = "Free Flow" | "Moderate" | "Heavy" | "Severe";

export interface Road {
  road_id: string;
  name: string;
  road_type: string;
  corridor: string;
  lanes: number;
  speed_limit: number;
  free_flow_speed: number;
  capacity: number;
  length_km: number;
  alpha?: number;
  beta?: number;
  demand_factor?: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  lat: number;
  lon: number;
  path?: [number, number][];
  path_source?: string;
  geometry_km?: number;
  segments?: PathSegment[];
  center?: [number, number];
  speed?: number;
  volume?: number;
  congestion?: CongestionLevel;
  ratio?: number;
  change_1h?: number;
  trend?: "improving" | "worsening" | "steady";
  sparkline?: number[];
  latest_timestamp?: string;
}

export interface PathSegment {
  index: number;
  from: [number, number];
  to: [number, number];
  distance_km: number;
}

export interface RouteDefinition {
  route_id: string;
  name: string;
  description: string;
  corridor_ids: string[];
  color: string;
  distance_km?: number;
}

export interface RouteSegment {
  road_id: string;
  index: number;
  from: [number, number];
  to: [number, number];
  distance_km: number;
  duration_min: number;
  speed: number;
  congestion_level: CongestionLevel;
}

export interface RouteLeg {
  road_id: string;
  name: string;
  distance_km: number;
  geometry_km: number;
  path_source: string;
  speed: number;
  free_flow_speed: number;
  speed_ratio: number;
  congestion_level: CongestionLevel;
  duration_min: number;
  segments: RouteSegment[];
}

export interface RouteEstimate {
  route: RouteDefinition;
  corridor_ids: string[];
  target_time: string;
  horizon: number;
  model_used: string;
  weather_source: "simulated" | "live";
  distance_km: number;
  duration_min: number;
  avg_speed: number;
  avg_free_flow_speed: number;
  speed_ratio: number;
  congestion_level: CongestionLevel;
  worst_leg: { road_id: string; name: string; congestion_level: CongestionLevel; speed: number };
  legs: RouteLeg[];
  segments: RouteSegment[];
  method: string;
  notes: string[];
}

export interface LiveWeather {
  available: boolean;
  source: string;
  stale: boolean;
  fallback_reason: string | null;
  fetched_at: string | null;
  observed_at?: string | null;
  location: { name: string; lat: number; lon: number };
  weather_main: string;
  temp_c: number;
  rain_1h: number;
  snow_1h: number;
  clouds_all: number;
  humidity?: number | null;
  wind_kph?: number | null;
  wmo_code?: number | null;
  wmo_text?: string;
  note: string;
  cache_age_seconds?: number | null;
}

export interface HourlyPoint {
  hour: number;
  speed: number;
  p10: number;
  p90: number;
  volume: number;
  congestion_share: number;
  n: number;
}

export interface DailyPoint {
  day: number;
  day_name: string;
  speed: number;
  volume: number;
  congestion_share: number;
  n: number;
}

export interface WeatherPoint {
  weather: string;
  speed: number;
  volume: number;
  congestion_share: number;
  count: number;
  share: number;
}

export interface TimeseriesPoint {
  timestamp: string;
  speed: number | null;
  volume: number | null;
  congestion?: CongestionLevel;
  congestion_risk?: number;
}

export interface Figure {
  file: string;
  title: string;
  description: string;
}

export interface Overview {
  rows: number;
  roads: number;
  start: string;
  end: string;
  latest_timestamp: string;
  avg_speed: number;
  avg_volume: number;
  congestion_mix: Record<CongestionLevel, number>;
  heavy_share: number;
  peak_hour: number;
  peak_hour_speed: number;
  worst_road: string;
  worst_road_name: string;
  best_road: string;
  best_road_name: string;
  weather_impact: WeatherPoint[];
  model: {
    name: string;
    mae: number;
    rmse: number;
    r2: number;
    f1_weighted: number;
    rf_mae: number;
    best_ts: string | null;
    best_ts_mae: number | null;
  };
  generalization: {
    seen_time_mae: number;
    unseen_time_mae: number;
    unseen_roads_warm_mae: number;
    unseen_roads_cold_mae: number;
    held_out_roads: string[];
  };
  data_quality: {
    missing_speed_pct: number;
    missing_volume_pct: number;
    missing_weather_pct: number;
    outliers_removed: { speed: number; volume: number };
    weather_imputed_rows: number;
    calibration_source: string;
    calibration_rows: number;
  };
}

export interface Calibration {
  source: string;
  rows: number;
  date_range: string[] | null;
  real_weekday: number[];
  real_weekend: number[];
  synthetic_weekday: number[];
  synthetic_weekend: number[];
  correlation_weekday: number;
  correlation_weekend: number;
  mae_weekday: number;
  mae_weekend: number;
  weather_mix_real: Record<string, number>;
  weather_mix_synthetic: Record<string, number>;
  notes: string;
}

export interface ModelInfo {
  dataset: Record<string, any>;
  calibration: Calibration;
  training: Record<string, any>;
  classes: string[];
  thresholds: Record<string, number>;
  horizons: number[];
  primary_horizon: number;
  figures: Figure[];
  latest_timestamp: string;
  dataset_start: string;
  served_model: string;
  feature_count: number;
  served_model_rationale?: {
    served: string;
    per_horizon: { horizon: number; xgboost_mae: number; ar_ridge_mae: number; mae_gap: number; xgboost_f1_weighted: number }[];
    reasons: string[];
    note: string;
  };
  geometry?: Record<string, any>;
  data_mode?: Record<string, any>;
}

export interface PredictionFactor {
  key: string;
  label: string;
  delta: number;
  direction: "reduces" | "adds" | "neutral";
  text: string;
}

export interface ForecastPoint {
  timestamp: string;
  speed: number;
  low: number;
  high: number;
  congestion: CongestionLevel;
}

export interface Prediction {
  road_id: string;
  road_name: string;
  road: Road & { status?: Road };
  target_time: string;
  feature_cutoff: string;
  horizon: number;
  model_used: "xgboost" | "random_forest";
  model_label: string;
  speed: number;
  speed_unit: string;
  congestion_level: CongestionLevel;
  congestion_thresholds: Record<string, number>;
  free_flow_speed: number;
  speed_ratio: number;
  travel_time_min: number;
  confidence: "high" | "medium" | "low";
  uncertainty: { sigma: number; low: number; high: number; method: string };
  probabilities: { class: CongestionLevel; probability: number }[];
  classifier_top: CongestionLevel;
  classifier_agrees: boolean;
  explanation: string;
  factors: PredictionFactor[];
  forecast_curve: ForecastPoint[];
  recent_history: { timestamp: string; speed: number | null; volume: number | null; congestion?: CongestionLevel }[];
  latest_observation: { timestamp: string; speed: number } | null;
  typical_speed: number | null;
  recent_slowdown: number | null;
  weather: { weather_main: string; temp_c: number; rain_1h: number; snow_1h: number; clouds_all: number };
  weather_source: "simulated" | "live";
  weather_note: string;
  incident: boolean;
  incident_severity: number;
  cold_start: boolean;
  extrapolated: boolean;
  history_rows: number;
  split_label: string;
  data_notes: string[];
  generated_at: string;
}

export interface Metrics {
  models: Record<string, Record<string, any>>;
  generalization: any;
  diagnostics: any;
  missingness: any;
  cleaning: any;
  calibration: Calibration;
  training: Record<string, any>;
  dataset: Record<string, any>;
  classes: string[];
  thresholds: Record<string, number>;
  horizons: number[];
  primary_horizon: number;
  [key: string]: any;
}

export interface Analytics {
  overview: Overview;
  roads: Road[];
  hourly: Record<string, HourlyPoint[]>;
  daily: Record<string, DailyPoint[]>;
  weather: Record<string, WeatherPoint[]>;
  heatmap: Record<string, (number | null)[][]>;
  timeseries: Record<string, TimeseriesPoint[]>;
  status: Road[];
  calibration: Calibration;
  figures: Figure[];
  model_snapshot: any;
}

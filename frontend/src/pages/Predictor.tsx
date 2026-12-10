import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CalendarClock,
  CheckCircle2,
  Cloud,
  CloudDrizzle,
  CloudFog,
  CloudLightning,
  CloudRain,
  CloudSnow,
  CloudSun,
  Clock3,
  Compass,
  Gauge,
  Info,
  Loader2,
  MapPin,
  Route as RouteIcon,
  Sparkles,
  Sun,
  Thermometer,
  Wind,
} from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import MapPanel from "../components/MapPanel";
import { useAppData } from "../context";
import {
  COLORS,
  CardSkeleton,
  ChartCard,
  CongestionBadge,
  DataModeBadge,
  ErrorState,
  HelpTip,
  Segmented,
  Skeleton,
  Switch,
  axisProps,
  congestionColor,
  formatDateTime,
  formatNumber,
  formatPct,
  formatTime,
  joinInput,
  splitInput,
  addHours,
  toInputDateTime,
  tooltipStyle,
} from "../components/ui";
import type { LiveWeather, Prediction, RouteDefinition, RouteEstimate } from "../types";

const WEATHER_OPTIONS = [
  "Clear",
  "Clouds",
  "Mist",
  "Haze",
  "Fog",
  "Drizzle",
  "Rain",
  "Snow",
  "Thunderstorm",
  "Smoke",
  "Squall",
];

function WeatherIcon({ weather, size = 18 }: { weather: string; size?: number }) {
  switch (weather) {
    case "Clear":
      return <Sun size={size} />;
    case "Clouds":
      return <Cloud size={size} />;
    case "Mist":
    case "Fog":
      return <CloudFog size={size} />;
    case "Haze":
    case "Smoke":
      return <Wind size={size} />;
    case "Drizzle":
      return <CloudDrizzle size={size} />;
    case "Rain":
      return <CloudRain size={size} />;
    case "Snow":
      return <CloudSnow size={size} />;
    case "Thunderstorm":
    case "Squall":
      return <CloudLightning size={size} />;
    default:
      return <CloudSun size={size} />;
  }
}

function FactorIcon({ factor }: { factor: string }) {
  switch (factor) {
    case "weather":
      return <CloudRain size={16} />;
    case "time":
      return <Clock3 size={16} />;
    case "history":
      return <Activity size={16} />;
    case "incident":
      return <AlertTriangle size={16} />;
    default:
      return <Info size={16} />;
  }
}

function nextSaturday(date: string): string {
  const value = new Date(`${date}T12:00:00`);
  const delta = (6 - value.getDay() + 7) % 7 || 7;
  value.setDate(value.getDate() + delta);
  return toInputDateTime(value).slice(0, 10);
}

export default function Predictor() {
  const { roads, routes, modelInfo, loading: appLoading } = useAppData();
  const [searchParams, setSearchParams] = useSearchParams();
  const initialRoad = searchParams.get("road") ?? "R01";
  const [roadId, setRoadId] = useState(initialRoad);
  const [date, setDate] = useState("");
  const [time, setTime] = useState("08:00");
  const [weather, setWeather] = useState("Clear");
  const [temperature, setTemperature] = useState("");
  const [horizon, setHorizon] = useState(1);
  const [incident, setIncident] = useState(false);
  const [model, setModel] = useState<"xgboost" | "random_forest">("xgboost");
  const [result, setResult] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [autoPredict, setAutoPredict] = useState(true);
  const [selectedRouteId, setSelectedRouteId] = useState<string | null>(null);
  const [routeEstimate, setRouteEstimate] = useState<RouteEstimate | null>(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeError, setRouteError] = useState<string | null>(null);
  const [mapMode, setMapMode] = useState<"corridors" | "route">("corridors");
  const [speedMode, setSpeedMode] = useState<"now" | "predicted">("now");
  const [predictedMap, setPredictedMap] = useState<Record<string, Prediction>>({});
  const [originId, setOriginId] = useState("");
  const [destinationId, setDestinationId] = useState("");
  const [customRoute, setCustomRoute] = useState<RouteDefinition | null>(null);
  const [liveWeatherOn, setLiveWeatherOn] = useState(false);
  const [liveWeather, setLiveWeather] = useState<LiveWeather | null>(null);
  const [liveWeatherLoading, setLiveWeatherLoading] = useState(false);
  const [liveWeatherError, setLiveWeatherError] = useState<string | null>(null);
  const didInit = useRef(false);

  const selectedRoad = useMemo(() => roads.find((road) => road.road_id === roadId), [roads, roadId]);
  const allRoutes = useMemo(
    () => (customRoute ? [...routes, customRoute] : routes),
    [routes, customRoute],
  );
  const selectedRoute = useMemo(
    () => allRoutes.find((route) => route.route_id === selectedRouteId) ?? null,
    [allRoutes, selectedRouteId],
  );
  const corridors = useMemo(() => Array.from(new Set(roads.map((road) => road.corridor))), [roads]);

  useEffect(() => {
    const queryRoad = searchParams.get("road");
    if (queryRoad && roads.some((road) => road.road_id === queryRoad)) {
      setRoadId(queryRoad);
      setSelectedRouteId(null);
      setRouteEstimate(null);
      setRouteError(null);
    }
  }, [searchParams, roads]);

  useEffect(() => {
    if (!modelInfo || didInit.current) return;
    const next = modelInfo.latest_timestamp;
    const parts = splitInput(next);
    setDate(parts.date);
    setTime(parts.time);
    didInit.current = true;
  }, [modelInfo]);

  const buildPayload = useCallback(
    (id: string) => {
      const payload: Record<string, unknown> = {
        road_id: id,
        target_time: joinInput(date, time),
        weather,
        horizon,
        incident,
        incident_severity: 0.6,
        model,
        weather_source: liveWeatherOn && liveWeather?.available ? "live" : "simulated",
      };
      if (temperature.trim() !== "") payload.temperature_c = Number(temperature);
      return payload;
    },
    [date, time, weather, horizon, incident, model, temperature, liveWeatherOn, liveWeather],
  );

  const runRoute = useCallback(
    async (route: RouteDefinition) => {
      if (!date || !time) return;
      setRouteLoading(true);
      setRouteError(null);
      try {
        const estimate = await api.routeEstimate({ ...buildPayload(route.corridor_ids[0]), corridor_ids: route.corridor_ids });
        setRouteEstimate(estimate);
      } catch (err) {
        setRouteError((err as Error).message);
        setRouteEstimate(null);
      } finally {
        setRouteLoading(false);
      }
    },
    [buildPayload, date, time],
  );

  const toggleLiveWeather = useCallback(async (enabled: boolean) => {
    setLiveWeatherOn(enabled);
    if (!enabled) {
      setLiveWeatherError(null);
      return;
    }
    setLiveWeatherLoading(true);
    setLiveWeatherError(null);
    try {
      const payload = await api.liveWeather();
      setLiveWeather(payload);
      if (payload.available) {
        setWeather(payload.weather_main);
        setTemperature(String(Math.round(payload.temp_c)));
        setAutoPredict(true);
      } else {
        setLiveWeatherError(payload.fallback_reason ?? "Live weather is not available.");
      }
    } catch (err) {
      setLiveWeatherError((err as Error).message);
    } finally {
      setLiveWeatherLoading(false);
    }
  }, []);

  const fetchAllPredictions = useCallback(
    async () => {
      if (!date || !time || !roads.length) return;
      try {
        const results = await Promise.all(roads.map((road) => api.predict(buildPayload(road.road_id))));
        setPredictedMap(Object.fromEntries(results.map((result) => [result.road_id, result])));
      } catch {
        setPredictedMap({});
      }
    },
    [roads, buildPayload, date, time],
  );

  useEffect(() => {
    if (speedMode === "predicted") void fetchAllPredictions();
  }, [speedMode, fetchAllPredictions]);

  const submit = useCallback(async () => {
    if (!date || !time) {
      setError("Choose a date and time for the forecast.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const prediction = await api.predict(buildPayload(roadId));
      setResult(prediction);
      if (selectedRoute) void runRoute(selectedRoute);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, [roadId, buildPayload, selectedRoute, runRoute]);

  useEffect(() => {
    if (!autoPredict || !date || !time || !roads.length) return;
    setAutoPredict(false);
    void submit();
  }, [autoPredict, date, time, roads.length, submit]);

  const applyPreset = (preset: string) => {
    if (!date) return;
    if (preset === "morning") {
      setTime("08:00");
      setWeather("Rain");
      setHorizon(1);
      setIncident(false);
    } else if (preset === "midday") {
      setTime("12:30");
      setWeather("Clear");
      setHorizon(1);
      setIncident(false);
    } else if (preset === "evening") {
      setTime("17:30");
      setWeather("Clouds");
      setHorizon(1);
      setIncident(false);
    } else if (preset === "weekend") {
      setDate(nextSaturday(date));
      setTime("12:00");
      setWeather("Clear");
      setHorizon(1);
      setIncident(false);
    } else if (preset === "incident") {
      setTime("08:15");
      setWeather("Rain");
      setHorizon(1);
      setIncident(true);
    }
    setAutoPredict(true);
  };

  useEffect(() => {
    if (!originId || !destinationId || originId === destinationId) {
      if (customRoute) {
        setCustomRoute(null);
        if (selectedRouteId === customRoute.route_id) {
          setSelectedRouteId(null);
          setRouteEstimate(null);
          setRouteError(null);
        }
      }
      return;
    }
    const originRoad = roads.find((road) => road.road_id === originId);
    const destinationRoad = roads.find((road) => road.road_id === destinationId);
    if (!originRoad || !destinationRoad) return;
    const id = `custom-${originId}-${destinationId}`;
    const route: RouteDefinition = {
      route_id: id,
      name: `${originRoad.name} → ${destinationRoad.name}`,
      description: "Custom route between the selected origin and destination corridors.",
      corridor_ids: [originId, destinationId],
      color: "#7c3aed",
      distance_km: Number((originRoad.length_km + destinationRoad.length_km).toFixed(1)),
    };
    setCustomRoute(route);
    setSelectedRouteId(id);
    setRouteEstimate(null);
    setRouteError(null);
    void runRoute(route);
  }, [originId, destinationId, roads, runRoute]);

  const selectRoad = useCallback(
    (id: string) => {
      setSelectedRouteId(null);
      setCustomRoute(null);
      setOriginId("");
      setDestinationId("");
      setRouteEstimate(null);
      setRouteError(null);
      setRoadId(id);
      setSearchParams({ road: id }, { replace: true });
      setAutoPredict(true);
    },
    [setSearchParams],
  );

  const selectRoute = (id: string) => {
    const route = allRoutes.find((item) => item.route_id === id);
    if (!route) return;
    setCustomRoute(null);
    setOriginId("");
    setDestinationId("");
    setSelectedRouteId(id);
    setRouteEstimate(null);
    setRouteError(null);
    void runRoute(route);
  };

  const clearRoute = () => {
    setSelectedRouteId(null);
    setCustomRoute(null);
    setOriginId("");
    setDestinationId("");
    setRouteEstimate(null);
    setRouteError(null);
  };

  const intervalLeft = result ? Math.max(0, Math.min(100, (result.uncertainty.low / result.free_flow_speed) * 100)) : 0;
  const intervalRight = result ? Math.max(0, Math.min(100, (result.uncertainty.high / result.free_flow_speed) * 100)) : 0;
  const speedLeft = result ? Math.max(0, Math.min(100, (result.speed / result.free_flow_speed) * 100)) : 0;

  return (
    <div className="page page--predictor">
      <MapPanel
        roads={roads}
        routes={allRoutes}
        selectedRoadId={roadId}
        selectedRouteId={selectedRouteId}
        mode={mapMode}
        onModeChange={setMapMode}
        speedMode={speedMode}
        onSpeedModeChange={setSpeedMode}
        predictedByRoad={predictedMap}
        horizon={horizon}
        originId={originId}
        destinationId={destinationId}
        onOriginChange={setOriginId}
        onDestinationChange={setDestinationId}
        selectedRoad={selectedRoad}
        result={result}
        loading={loading}
        routeEstimate={routeEstimate}
        routeLoading={routeLoading}
        routeError={routeError}
        onSelectRoad={selectRoad}
        onSelectRoute={selectRoute}
        onClearRoute={clearRoute}
        onRetryRoute={() => {
          if (selectedRoute) void runRoute(selectedRoute);
        }}
        onPredict={() => void submit()}
      />

      <div className="predictor-grid">
        <aside className="card predictor-form">
          <header className="form-head">
            <div>
              <span className="eyebrow">Scenario builder</span>
              <h3>Plan a trip</h3>
              <p>Pick a corridor, a time and the conditions. The model uses only data available before the forecast.</p>
              <div className="form-badges">
                <DataModeBadge mode="simulated" />
                {liveWeatherOn && liveWeather?.available ? <DataModeBadge mode="live" /> : null}
                <DataModeBadge mode="forecast" />
              </div>
            </div>
            <Compass size={22} className="muted-icon" />
          </header>

          <div className="field">
            <label htmlFor="road">Corridor</label>
            <select
              id="road"
              value={roadId}
              onChange={(event) => {
                setRoadId(event.target.value);
                setSelectedRouteId(null);
                setRouteEstimate(null);
                setRouteError(null);
              }}
            >
              {corridors.map((corridor) => (
                <optgroup key={corridor} label={corridor}>
                  {roads
                    .filter((road) => road.corridor === corridor)
                    .map((road) => (
                      <option key={road.road_id} value={road.road_id}>
                        {road.road_id} · {road.name}
                      </option>
                    ))}
                </optgroup>
              ))}
            </select>
            {selectedRoad ? (
              <div className="road-facts">
                <span>
                  <RouteIcon size={13} /> {selectedRoad.road_type}
                </span>
                <span>{selectedRoad.lanes} lanes</span>
                <span>{selectedRoad.free_flow_speed} km/h free flow</span>
                <span>{selectedRoad.length_km} km</span>
              </div>
            ) : null}
          </div>

          <div className="field-row">
            <div className="field">
              <label htmlFor="date">Date</label>
              <input id="date" type="date" value={date} onChange={(event) => setDate(event.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="time">Time</label>
              <input id="time" type="time" value={time} onChange={(event) => setTime(event.target.value)} />
            </div>
          </div>

          <div className="field-row">
            <div className="field">
              <label htmlFor="weather">Weather</label>
              <div className="select-with-icon">
                <WeatherIcon weather={weather} size={16} />
                <select
                  id="weather"
                  value={weather}
                  disabled={liveWeatherOn && Boolean(liveWeather?.available)}
                  onChange={(event) => setWeather(event.target.value)}
                >
                  {WEATHER_OPTIONS.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="field">
              <label htmlFor="temperature">
                Temperature <span className="label-hint">optional</span>
              </label>
              <div className="input-with-icon">
                <Thermometer size={15} />
                <input
                  id="temperature"
                  type="number"
                  min={-40}
                  max={55}
                  placeholder="Auto"
                  value={temperature}
                  onChange={(event) => setTemperature(event.target.value)}
                />
              </div>
            </div>
          </div>

          <div className="live-weather">
            <Switch
              checked={liveWeatherOn}
              onChange={(value) => void toggleLiveWeather(value)}
              label="Live weather (Hubballi)"
              description="Fetch the current reading from Open-Meteo. Traffic values stay simulated."
            />
            {liveWeatherLoading ? (
              <p className="live-weather__note">
                <Loader2 size={13} className="spin" /> Fetching the live reading…
              </p>
            ) : null}
            {liveWeather && !liveWeatherLoading ? (
              <div className="live-weather__card">
                <div>
                  <strong>
                    {formatNumber(liveWeather.temp_c, 0)} °C · {liveWeather.weather_main}
                  </strong>
                  <small>
                    {liveWeather.wmo_text} · {liveWeather.location.name} ·{" "}
                    {liveWeather.stale ? "cached, stale" : "fresh"} · {liveWeather.source}
                  </small>
                </div>
                <WeatherIcon weather={liveWeather.weather_main} size={18} />
              </div>
            ) : null}
            {liveWeatherError ? (
              <p className="live-weather__error">
                <AlertTriangle size={13} /> {liveWeatherError}
              </p>
            ) : null}
            {liveWeather?.note ? <p className="live-weather__note">{liveWeather.note}</p> : null}
          </div>

          <div className="field">
            <label>
              Forecast horizon <HelpTip text="1h uses the last observation. 3h and 6h use observations further back, so the model must forecast further ahead." />
            </label>
            <Segmented
              ariaLabel="Forecast horizon"
              value={horizon}
              onChange={setHorizon}
              options={[
                { label: "1 hour", value: 1 },
                { label: "3 hours", value: 3 },
                { label: "6 hours", value: 6 },
              ]}
            />
          </div>

          <div className="field">
            <label>Model</label>
            <Segmented
              ariaLabel="Prediction model"
              value={model}
              onChange={(value) => setModel(value as "xgboost" | "random_forest")}
              options={[
                { label: "XGBoost", value: "xgboost" },
                { label: "Random Forest", value: "random_forest" },
              ]}
            />
          </div>

          <Switch
            checked={incident}
            onChange={setIncident}
            label="Reported incident"
            description="Assume a crash or blockage near the corridor."
          />

          <button type="button" className="btn btn--primary btn--block" onClick={() => void submit()} disabled={loading}>
            {loading ? <Loader2 size={16} className="spin" /> : <Gauge size={16} />}
            {loading ? "Predicting…" : "Predict traffic"}
          </button>

          <div className="presets">
            <span className="presets__label">Scenario presets</span>
            <div className="presets__grid">
              <button type="button" onClick={() => applyPreset("morning")}>
                <CloudRain size={14} /> Morning + rain
              </button>
              <button type="button" onClick={() => applyPreset("midday")}>
                <Sun size={14} /> Midday clear
              </button>
              <button type="button" onClick={() => applyPreset("evening")}>
                <Cloud size={14} /> Evening peak
              </button>
              <button type="button" onClick={() => applyPreset("weekend")}>
                <CalendarClock size={14} /> Weekend trip
              </button>
              <button type="button" onClick={() => applyPreset("incident")}>
                <AlertTriangle size={14} /> Incident
              </button>
            </div>
          </div>

          <p className="form-note">
            <Info size={13} /> Traffic speeds and volumes are simulated and calibrated, not measured. The model uses
            calendar, weather, road metadata and past-only lag features. The target speed is never an input.
          </p>
        </aside>

        <div className="predictor-result">
          {error ? <ErrorState message={error} onRetry={() => void submit()} /> : null}

          {loading && !result ? (
            <div className="result-stack">
              <CardSkeleton height={280} />
              <CardSkeleton height={220} />
            </div>
          ) : null}

          {!loading && !result && !error ? (
            <div className="card empty-result">
              <span className="empty-result__icon">
                <Gauge size={26} />
              </span>
              <h3>Ready when you are</h3>
              <p>Choose a corridor and time, then run a prediction. The result includes a speed forecast, congestion tier, uncertainty and a plain-English explanation.</p>
              <button type="button" className="btn btn--primary" onClick={() => void submit()}>
                Run prediction <ArrowRight size={15} />
              </button>
            </div>
          ) : null}

          {result ? (
            <div className={loading ? "result-stack is-refreshing" : "result-stack"}>
              <section className="card result-hero">
                <div className="result-hero__top">
                  <div>
                    <span className="eyebrow">
                      <MapPin size={13} /> {result.road_id} · {result.road_name}
                    </span>
                    <h2>{formatDateTime(result.target_time)}</h2>
                    <p className="result-hero__sub">
                      {result.model_label} · {result.horizon}h horizon · {result.split_label}
                    </p>
                  </div>
                  <div className="result-hero__chips">
                    {result.cold_start ? (
                      <span className="chip chip--warning">
                        <AlertTriangle size={13} /> Cold start
                      </span>
                    ) : null}
                    {result.extrapolated ? (
                      <span className="chip chip--warning">
                        <CalendarClock size={13} /> Extrapolated
                      </span>
                    ) : null}
                    {result.weather_source === "live" ? (
                      <span className="chip chip--live">
                        <Cloud size={13} /> Live weather
                      </span>
                    ) : (
                      <span className="chip">
                        <Cloud size={13} /> Simulated weather
                      </span>
                    )}
                    <span className={`confidence confidence--${result.confidence}`}>
                      <CheckCircle2 size={13} /> {result.confidence} confidence
                    </span>
                  </div>
                </div>

                <div className="result-hero__main">
                  <div className="speed-block">
                    <div className="speed-block__value">
                      {formatNumber(result.speed, 1)}
                      <span>km/h</span>
                    </div>
                    <div className="speed-block__meta">
                      <CongestionBadge level={result.congestion_level} />
                      <span>{formatPct(result.speed_ratio, 0)} of free flow</span>
                    </div>
                  </div>
                  <div className="result-hero__side">
                    <div>
                      <span>Travel time</span>
                      <strong>{formatNumber(result.travel_time_min, 0)} min</strong>
                      <small>{result.road.length_km} km corridor</small>
                    </div>
                    <div>
                      <span>Free-flow speed</span>
                      <strong>{formatNumber(result.free_flow_speed, 0)} km/h</strong>
                      <small>{result.road.road_type}</small>
                    </div>
                    <div>
                      <span>Weather</span>
                      <strong className="weather-inline">
                        <WeatherIcon weather={result.weather.weather_main} size={16} />
                        {result.weather.weather_main}
                      </strong>
                      <small>{formatNumber(result.weather.temp_c, 0)} °C</small>
                    </div>
                  </div>
                </div>

                <div className="interval-block">
                  <div className="interval-block__head">
                    <span>
                      Expected range <HelpTip text={result.uncertainty.method} />
                    </span>
                    <span>
                      {formatNumber(result.uncertainty.low, 1)}–{formatNumber(result.uncertainty.high, 1)} km/h
                    </span>
                  </div>
                  <div className="interval-track">
                    <div
                      className="interval-band"
                      style={{ left: `${intervalLeft}%`, width: `${Math.max(intervalRight - intervalLeft, 1)}%` }}
                    />
                    <div className="interval-marker" style={{ left: `${speedLeft}%` }} />
                    <div className="interval-freeflow" />
                  </div>
                  <div className="interval-labels">
                    <span>0</span>
                    <span>Free flow {formatNumber(result.free_flow_speed, 0)}</span>
                  </div>
                </div>

                <div className="result-hero__notes">
                  {result.latest_observation ? (
                    <span>
                      <Activity size={13} /> Latest reading {formatNumber(result.latest_observation.speed, 1)} km/h at{" "}
                      {formatTime(result.latest_observation.timestamp)}
                    </span>
                  ) : (
                    <span>
                      <Info size={13} /> No recent sensor history for this corridor.
                    </span>
                  )}
                  {result.recent_slowdown !== null ? (
                    <span className={result.recent_slowdown < -3 ? "text-warn" : ""}>
                      {result.recent_slowdown < 0 ? "▼" : "▲"} {formatNumber(Math.abs(result.recent_slowdown), 1)} km/h
                      vs typical for this hour
                    </span>
                  ) : null}
                  <span>
                    <Clock3 size={13} /> Uses history up to {formatDateTime(result.feature_cutoff)}
                  </span>
                </div>
              </section>

              <section className="grid grid--result">
                <div className="card explanation-card">
                  <header className="chart-card__head">
                    <div>
                      <h3>Why this forecast?</h3>
                      <p>Each factor is compared with a neutral value, one at a time.</p>
                    </div>
                    <Sparkles size={18} className="muted-icon" />
                  </header>
                  <p className="explanation-summary">{result.explanation}</p>
                  <div className="factor-list">
                    {result.factors.map((factor) => (
                      <div key={factor.key} className="factor">
                        <span className={`factor__icon factor__icon--${factor.key}`}>
                          <FactorIcon factor={factor.key} />
                        </span>
                        <div className="factor__body">
                          <div className="factor__head">
                            <strong>{factor.label}</strong>
                            <span
                              className={
                                factor.delta > 0.5
                                  ? "factor__delta factor__delta--down"
                                  : factor.delta < -0.5
                                    ? "factor__delta factor__delta--up"
                                    : "factor__delta"
                              }
                            >
                              {factor.delta > 0.5
                                ? `−${formatNumber(factor.delta, 1)} km/h`
                                : factor.delta < -0.5
                                  ? `+${formatNumber(Math.abs(factor.delta), 1)} km/h`
                                  : "neutral"}
                            </span>
                          </div>
                          <p>{factor.text}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                  {!result.classifier_agrees ? (
                    <p className="agreement-note">
                      <Info size={13} /> The classifier's top class is <b>{result.classifier_top}</b>. The badge follows
                      the predicted speed tier, so the two views can differ near a threshold.
                    </p>
                  ) : null}
                </div>

                <div className="card probability-card">
                  <header className="chart-card__head">
                    <div>
                      <h3>Congestion probabilities</h3>
                      <p>XGBoost classifier over four tiers.</p>
                    </div>
                    <Gauge size={18} className="muted-icon" />
                  </header>
                  <div className="probability-list">
                    {result.probabilities.map((item) => (
                      <div key={item.class} className="probability-row">
                        <div className="probability-row__head">
                          <span>{item.class}</span>
                          <strong>{formatPct(item.probability, 1)}</strong>
                        </div>
                        <div className="probability-track">
                          <div
                            className="probability-fill"
                            style={{
                              width: `${Math.max(item.probability * 100, 1)}%`,
                              background: congestionColor(item.class),
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                  <div className="probability-note">
                    <span>Classifier top</span>
                    <CongestionBadge level={result.classifier_top} size="sm" />
                  </div>
                  <div className="threshold-note">
                    <HelpTip text="Free Flow > 35 km/h; Moderate 25–35 km/h; Heavy 18–25 km/h; Severe < 18 km/h." />
                    Tiers use absolute speed in km/h.
                  </div>
                </div>
              </section>

              <section className="grid grid--two">
                <ChartCard
                  title="Next 12 hours"
                  subtitle={`Same ${result.horizon}h horizon and scenario. The shaded band is the 90% interval.`}
                  action={<span className="chip">{result.model_label}</span>}
                >
                  <div className="chart-wrap chart-wrap--md">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={result.forecast_curve} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                        <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="timestamp" tickFormatter={formatTime} {...axisProps} minTickGap={24} />
                        <YAxis {...axisProps} domain={["auto", "auto"]} />
                        <Tooltip
                          contentStyle={tooltipStyle}
                          labelFormatter={(value) => formatDateTime(String(value))}
                          formatter={(value: number, name: string) => [`${Number(value).toFixed(1)} km/h`, name]}
                        />
                        <Area type="monotone" dataKey="high" stroke="none" fill={COLORS.cyan} fillOpacity={0.14} />
                        <Area type="monotone" dataKey="low" stroke="none" fill={COLORS.panel} fillOpacity={1} />
                        <Line type="monotone" dataKey="speed" stroke={COLORS.cyan} strokeWidth={2.2} dot={false} />
                        <ReferenceLine x={result.forecast_curve[0]?.timestamp} stroke={COLORS.amber} strokeDasharray="4 4" />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </ChartCard>

                <ChartCard title="Recent sensor history" subtitle="Last 24 observed or short-gap-filled readings.">
                  <div className="chart-wrap chart-wrap--md">
                    {result.recent_history.length ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={result.recent_history} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                          <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                          <XAxis dataKey="timestamp" tickFormatter={formatTime} {...axisProps} minTickGap={28} />
                          <YAxis {...axisProps} domain={["auto", "auto"]} />
                          <Tooltip
                            contentStyle={tooltipStyle}
                            labelFormatter={(value) => formatDateTime(String(value))}
                            formatter={(value: number) => [`${Number(value).toFixed(1)} km/h`, "Speed"]}
                          />
                          <Line
                            type="monotone"
                            dataKey="speed"
                            stroke={COLORS.amber}
                            strokeWidth={2}
                            dot={false}
                            connectNulls
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="empty-chart">No recent history for this corridor.</div>
                    )}
                  </div>
                </ChartCard>
              </section>

              <section className="card notes-card">
                <header className="chart-card__head">
                  <div>
                    <h3>Data notes</h3>
                    <p>What the model used and what it could not use.</p>
                  </div>
                  <Info size={18} className="muted-icon" />
                </header>
                <ul className="notes-list">
                  {result.data_notes.map((note) => (
                    <li key={note}>
                      <CheckCircle2 size={14} /> {note}
                    </li>
                  ))}
                </ul>
                <div className="model-foot">
                  <span>
                    <Gauge size={13} /> {result.model_label}
                  </span>
                  <span>
                    <Activity size={13} /> {result.history_rows} history rows
                  </span>
                  <span>
                    <RouteIcon size={13} /> {modelInfo?.feature_count ?? 91} features
                  </span>
                  <span>
                    <Clock3 size={13} /> {result.horizon}h ahead
                  </span>
                </div>
              </section>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}

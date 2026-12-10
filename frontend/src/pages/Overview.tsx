import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Clock3,
  CloudRain,
  Gauge,
  Route as RouteIcon,
  Target,
  TrendingDown,
  Wind,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { useAppData } from "../context";
import CorridorMap from "../components/CorridorMap";
import {
  COLORS,
  CardSkeleton,
  ChartCard,
  CongestionBadge,
  ErrorState,
  HelpTip,
  Sparkline,
  StatCard,
  TrendPill,
  axisProps,
  congestionColor,
  formatDateTime,
  formatNumber,
  formatPct,
  formatTime,
  tooltipStyle,
} from "../components/ui";
import type { HourlyPoint, Overview as OverviewType, TimeseriesPoint, WeatherPoint } from "../types";

const TS_LABELS: Record<string, string> = {
  ar_ridge: "AR-Lag Ridge",
  harmonic_ridge: "Harmonic Ridge",
  seasonal_naive: "Seasonal Naive",
};

export default function Overview() {
  const { roads, network, modelInfo, loading: appLoading } = useAppData();
  const navigate = useNavigate();
  const [overview, setOverview] = useState<OverviewType | null>(network);
  const [hourly, setHourly] = useState<HourlyPoint[]>([]);
  const [weather, setWeather] = useState<WeatherPoint[]>([]);
  const [series, setSeries] = useState<TimeseriesPoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    Promise.all([api.overview(), api.hourly("all"), api.weather("all"), api.timeseries("all", 2)])
      .then(([overviewData, hourlyData, weatherData, seriesData]) => {
        if (!active) return;
        setOverview(overviewData);
        setHourly(hourlyData.data);
        setWeather(weatherData.data);
        setSeries(seriesData.data);
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (network && !overview) setOverview(network);
  }, [network, overview]);

  const worst = useMemo(() => {
    return [...roads]
      .filter((road) => road.ratio !== undefined)
      .sort((a, b) => (a.ratio ?? 1) - (b.ratio ?? 1))
      .slice(0, 5);
  }, [roads]);

  const best = useMemo(() => {
    return [...roads]
      .filter((road) => road.ratio !== undefined)
      .sort((a, b) => (b.ratio ?? 0) - (a.ratio ?? 0))
      .slice(0, 3);
  }, [roads]);

  const isBusy = loading || appLoading;

  if (error && !overview) {
    return <ErrorState message={error} onRetry={() => window.location.reload()} />;
  }

  return (
    <div className="page page--overview">
      <section className="hero">
        <div className="hero__copy">
          <span className="eyebrow">
            <span className="live-dot" /> Hubballi · {overview?.roads ?? 14} monitored corridors
          </span>
          <h2>See the city before you drive it.</h2>
          <p>
            Predict speed and congestion from the clock, the weather, road context and the last few hours of sensor
            history. Then test how the model behaves on roads and weeks it has never seen.
          </p>
          <div className="hero__actions">
            <Link to="/predictor" className="btn btn--primary">
              Plan a trip <ArrowRight size={16} />
            </Link>
            <Link to="/model-lab" className="btn btn--ghost">
              Open model lab
            </Link>
          </div>
        </div>
        <div className="hero__panel">
          <div className="hero__panel-head">
            <span>Network pulse</span>
            <span className="hero__panel-time">{overview ? formatDateTime(overview.latest_timestamp) : "—"}</span>
          </div>
          <div className="hero__gauge">
            <svg viewBox="0 0 120 70" aria-hidden="true">
              <path d="M 10 62 A 50 50 0 0 1 110 62" fill="none" stroke="rgba(37,99,235,0.16)" strokeWidth="8" strokeLinecap="round" />
              <path
                d="M 10 62 A 50 50 0 0 1 110 62"
                fill="none"
                stroke={COLORS.cyan}
                strokeWidth="8"
                strokeLinecap="round"
                strokeDasharray="157"
                strokeDashoffset={157 - (157 * Math.min((overview?.avg_speed ?? 0) / 90, 1))}
              />
            </svg>
            <div className="hero__gauge-value">
              <strong>{formatNumber(overview?.avg_speed, 1)}</strong>
              <span>km/h network average</span>
            </div>
          </div>
          <div className="hero__panel-grid">
            <div>
              <span>Heavy + severe</span>
              <strong>{formatPct(overview?.heavy_share)}</strong>
            </div>
            <div>
              <span>Peak congestion</span>
              <strong>{overview ? `${String(overview.peak_hour).padStart(2, "0")}:00` : "—"}</strong>
            </div>
            <div>
              <span>Model MAE</span>
              <strong>{formatNumber(overview?.model?.mae, 2)} km/h</strong>
            </div>
          </div>
        </div>
      </section>

      <section className="stat-grid">
        <StatCard
          icon={Gauge}
          label="Network speed"
          value={formatNumber(overview?.avg_speed, 1)}
          unit="km/h"
          hint="Mean observed speed across all 14 corridors in the simulated window."
          footer={<span className="muted">Free-flow reference varies by road type</span>}
        />
        <StatCard
          icon={AlertTriangle}
          label="Heavy congestion"
          value={formatPct(overview?.heavy_share)}
          tone="amber"
          hint="Share of road-hours in the Heavy or Severe tier. Tiers use absolute speed in km/h."
          footer={<span className="muted">Threshold: below 65% of free-flow speed</span>}
        />
        <StatCard
          icon={RouteIcon}
          label="Corridors"
          value={overview?.roads ?? roads.length}
          tone="green"
          hint="Expressway, arterial, sub-arterial and collector corridors in the simulated network."
          footer={<span className="muted">{formatNumber(overview?.rows)} hourly records</span>}
        />
        <StatCard
          icon={Target}
          label="Forecast error"
          value={formatNumber(overview?.model?.mae, 2)}
          unit="km/h"
          tone="purple"
          hint="Mean absolute error of the XGBoost speed model on the held-out final 15% of the timeline."
          footer={
            <span className="muted">
              R² {formatNumber(overview?.model?.r2, 3)} · F1 {formatNumber(overview?.model?.f1_weighted, 3)}
            </span>
          }
        />
      </section>

      <section className="grid grid--board">
        <ChartCard
          title="Corridor map"
          subtitle="Simulated speeds on street-following lines. Click a corridor to open the map and predictor."
          className="board-card"
          action={
            <span className="chip">
              <RouteIcon size={13} /> OpenStreetMap
            </span>
          }
        >
          {isBusy && !roads.length ? (
            <CardSkeleton height={470} />
          ) : (
            <CorridorMap roads={roads} onSelectRoad={(roadId) => navigate(`/predictor?road=${roadId}`)} height={470} />
          )}
        </ChartCard>

        <div className="card worst-card">
          <header className="chart-card__head">
            <div>
              <h3>Slowest corridors</h3>
              <p>Lowest speed relative to free flow right now.</p>
            </div>
            <TrendingDown size={18} className="muted-icon" />
          </header>
          <div className="worst-list">
            {worst.map((road) => (
              <button
                key={road.road_id}
                type="button"
                className="worst-row"
                onClick={() => navigate(`/predictor?road=${road.road_id}`)}
              >
                <span className="worst-row__rank">{road.road_id}</span>
                <span className="worst-row__body">
                  <span className="worst-row__name">{road.name}</span>
                  <span className="worst-row__meta">
                    {road.corridor} · {formatNumber(road.speed, 1)} km/h · {formatPct(road.ratio, 0)} of free flow
                  </span>
                </span>
                <Sparkline values={road.sparkline} color={congestionColor(road.congestion)} width={54} height={20} />
                <CongestionBadge level={road.congestion} size="sm" />
              </button>
            ))}
            {!worst.length ? <p className="muted">Corridor status is loading.</p> : null}
          </div>
          <div className="best-block">
            <span className="best-block__label">Free-flowing now</span>
            {best.map((road) => (
              <div key={road.road_id} className="best-row">
                <span>{road.name}</span>
                <strong>{formatNumber(road.speed, 1)} km/h</strong>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="grid grid--two">
        <ChartCard
          title="Network speed · last 48 hours"
          subtitle="Mean observed speed across all corridors."
          action={
            <span className="chip">
              <Activity size={13} /> 48h
            </span>
          }
        >
          <div className="chart-wrap chart-wrap--md">
            {isBusy && !series.length ? (
              <CardSkeleton height={260} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <defs>
                    <linearGradient id="speed-area" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={COLORS.cyan} stopOpacity={0.32} />
                      <stop offset="100%" stopColor={COLORS.cyan} stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="timestamp" tickFormatter={formatTime} {...axisProps} minTickGap={38} />
                  <YAxis {...axisProps} domain={["auto", "auto"]} tickFormatter={(value) => `${Math.round(value)}`} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    labelFormatter={(value) => formatDateTime(String(value))}
                    formatter={(value: number) => [`${Number(value).toFixed(1)} km/h`, "Speed"]}
                  />
                  <Area type="monotone" dataKey="speed" stroke={COLORS.cyan} strokeWidth={2} fill="url(#speed-area)" />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>

        <ChartCard
          title="Congestion by hour"
          subtitle="Share of road-hours in Heavy or Severe congestion."
          action={
            <span className="chip">
              <Clock3 size={13} /> 24h profile
            </span>
          }
        >
          <div className="chart-wrap chart-wrap--md">
            {isBusy && !hourly.length ? (
              <CardSkeleton height={260} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={hourly} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="hour" {...axisProps} tickFormatter={(value) => `${value}:00`} interval={3} />
                  <YAxis {...axisProps} tickFormatter={(value) => `${Math.round(value * 100)}%`} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    labelFormatter={(value) => `${value}:00`}
                    formatter={(value: number) => [`${(Number(value) * 100).toFixed(1)}%`, "Heavy + severe"]}
                  />
                  <Bar dataKey="congestion_share" radius={[4, 4, 0, 0]}>
                    {hourly.map((point) => (
                      <Cell
                        key={point.hour}
                        fill={point.congestion_share > 0.18 ? COLORS.red : point.congestion_share > 0.08 ? COLORS.amber : COLORS.cyan}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>
      </section>

      <section className="grid grid--three">
        <ChartCard title="Weather impact" subtitle="Average speed by observed weather state.">
          <div className="chart-wrap chart-wrap--sm">
            {isBusy && !weather.length ? (
              <CardSkeleton height={220} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={weather} layout="vertical" margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" {...axisProps} domain={[0, "auto"]} tickFormatter={(value) => `${Math.round(value)}`} />
                  <YAxis type="category" dataKey="weather" width={74} {...axisProps} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value: number) => [`${Number(value).toFixed(1)} km/h`, "Average speed"]}
                  />
                  <Bar dataKey="speed" radius={[0, 4, 4, 0]}>
                    {weather.map((point) => (
                      <Cell
                        key={point.weather}
                        fill={["Snow", "Rain", "Thunderstorm", "Fog", "Squall"].includes(point.weather) ? COLORS.amber : COLORS.cyan}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>

        <div className="card snapshot-card">
          <header className="chart-card__head">
            <div>
              <h3>Model snapshot</h3>
              <p>Held-out test performance at the 1-hour horizon.</p>
            </div>
            <Target size={18} className="muted-icon" />
          </header>
          <div className="snapshot-grid">
            <div>
              <span>XGBoost MAE</span>
              <strong>{formatNumber(overview?.model?.mae, 2)}</strong>
              <small>km/h</small>
            </div>
            <div>
              <span>Random Forest MAE</span>
              <strong>{formatNumber(overview?.model?.rf_mae, 2)}</strong>
              <small>km/h</small>
            </div>
            <div>
              <span>R²</span>
              <strong>{formatNumber(overview?.model?.r2, 3)}</strong>
              <small>speed regression</small>
            </div>
            <div>
              <span>Weighted F1</span>
              <strong>{formatNumber(overview?.model?.f1_weighted, 3)}</strong>
              <small>congestion class</small>
            </div>
          </div>
          <div className="snapshot-note">
            <Wind size={15} />
            <span>
              Best time-series baseline: <b>{TS_LABELS[overview?.model?.best_ts ?? ""] ?? "—"}</b> at{" "}
              {formatNumber(overview?.model?.best_ts_mae, 2)} km/h MAE.
            </span>
          </div>
          <Link to="/model-lab" className="text-link">
            Compare all models <ArrowRight size={14} />
          </Link>
        </div>

        <div className="card quality-card">
          <header className="chart-card__head">
            <div>
              <h3>Data quality</h3>
              <p>Missingness and cleaning at a glance.</p>
            </div>
            <CloudRain size={18} className="muted-icon" />
          </header>
          <div className="quality-list">
            <div>
              <span>Missing speed</span>
              <strong>{formatPct(overview?.data_quality?.missing_speed_pct)}</strong>
            </div>
            <div>
              <span>Missing weather</span>
              <strong>{formatPct(overview?.data_quality?.missing_weather_pct)}</strong>
            </div>
            <div>
              <span>Outliers removed</span>
              <strong>
                {formatNumber(
                  (overview?.data_quality?.outliers_removed?.speed ?? 0) +
                    (overview?.data_quality?.outliers_removed?.volume ?? 0),
                )}
              </strong>
            </div>
            <div>
              <span>Weather rows imputed</span>
              <strong>{formatNumber(overview?.data_quality?.weather_imputed_rows)}</strong>
            </div>
          </div>
          <p className="quality-note">
            <HelpTip text="Speed targets are never imputed. Charts use a short interpolation; training uses observed values only." />
            Calibrated with {formatNumber(overview?.data_quality?.calibration_rows)} real I-94 observations.
          </p>
          <Link to="/model-lab" className="text-link">
            Inspect the audit <ArrowRight size={14} />
          </Link>
        </div>
      </section>

      <section className="card callout">
        <div>
          <span className="eyebrow">Generalization</span>
          <h3>Does the model hold up on roads and weeks it has never seen?</h3>
          <p>
            The lab trains on earlier weeks and tests on the final 15% of the timeline. A second experiment holds out
            three corridors and measures warm-history and cold-start performance.
          </p>
        </div>
        <div className="callout__metrics">
          <div>
            <span>Seen time</span>
            <strong>{formatNumber(overview?.generalization?.seen_time_mae, 2)}</strong>
            <small>MAE km/h</small>
          </div>
          <div>
            <span>Unseen time</span>
            <strong>{formatNumber(overview?.generalization?.unseen_time_mae, 2)}</strong>
            <small>MAE km/h</small>
          </div>
          <div>
            <span>Unseen roads · warm</span>
            <strong>{formatNumber(overview?.generalization?.unseen_roads_warm_mae, 2)}</strong>
            <small>MAE km/h</small>
          </div>
          <div>
            <span>Unseen roads · cold</span>
            <strong>{formatNumber(overview?.generalization?.unseen_roads_cold_mae, 2)}</strong>
            <small>MAE km/h</small>
          </div>
        </div>
        <Link to="/model-lab" className="btn btn--ghost btn--sm">
          Open generalization view <ArrowRight size={14} />
        </Link>
      </section>
    </div>
  );
}

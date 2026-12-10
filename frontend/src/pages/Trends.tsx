import { useEffect, useMemo, useState } from "react";
import {
  BarChart3,
  CalendarDays,
  CloudRain,
  Gauge,
  Grid3X3,
  LineChart as LineChartIcon,
  Route as RouteIcon,
  ThermometerSun,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { useAppData } from "../context";
import {
  COLORS,
  CardSkeleton,
  ChartCard,
  CongestionBadge,
  ErrorState,
  Segmented,
  Sparkline,
  TrendPill,
  axisProps,
  congestionColor,
  formatNumber,
  formatPct,
  formatShortDate,
  formatTime,
  tooltipStyle,
} from "../components/ui";
import type { DailyPoint, HourlyPoint, TimeseriesPoint, WeatherPoint } from "../types";

const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

function heatColor(value: number | null, min: number, max: number): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "rgba(37,99,235,0.06)";
  const t = Math.max(0, Math.min(1, (value - min) / (max - min || 1)));
  const stops = [
    [220, 38, 38],
    [217, 119, 6],
    [37, 99, 235],
  ];
  const scaled = t * (stops.length - 1);
  const index = Math.min(Math.floor(scaled), stops.length - 2);
  const local = scaled - index;
  const color = stops[index].map((channel, i) => Math.round(channel + (stops[index + 1][i] - channel) * local));
  return `rgba(${color[0]}, ${color[1]}, ${color[2]}, 0.82)`;
}

export default function Trends() {
  const { roads, network } = useAppData();
  const [roadId, setRoadId] = useState("all");
  const [days, setDays] = useState(14);
  const [metric, setMetric] = useState<"speed" | "volume">("speed");
  const [series, setSeries] = useState<TimeseriesPoint[]>([]);
  const [hourly, setHourly] = useState<HourlyPoint[]>([]);
  const [daily, setDaily] = useState<DailyPoint[]>([]);
  const [weather, setWeather] = useState<WeatherPoint[]>([]);
  const [heatmap, setHeatmap] = useState<(number | null)[][]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    Promise.all([
      api.timeseries(roadId, days),
      api.hourly(roadId),
      api.daily(roadId),
      api.weather(roadId),
      api.heatmap(roadId),
    ])
      .then(([seriesData, hourlyData, dailyData, weatherData, heatmapData]) => {
        if (!active) return;
        setSeries(seriesData.data);
        setHourly(hourlyData.data);
        setDaily(dailyData.data);
        setWeather(weatherData.data);
        setHeatmap(heatmapData.data);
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
  }, [roadId, days]);

  const selectedRoad = useMemo(() => roads.find((road) => road.road_id === roadId), [roads, roadId]);
  const heatValues = useMemo(() => heatmap.flat().filter((value): value is number => value !== null && !Number.isNaN(value)), [heatmap]);
  const heatMin = heatValues.length ? Math.min(...heatValues) : 0;
  const heatMax = heatValues.length ? Math.max(...heatValues) : 1;
  const sortedRoads = useMemo(
    () => [...roads].sort((a, b) => (a.ratio ?? 1) - (b.ratio ?? 1)),
    [roads],
  );

  if (error) {
    return <ErrorState message={error} onRetry={() => window.location.reload()} />;
  }

  return (
    <div className="page page--trends">
      <section className="card filter-bar">
        <div className="filter-bar__group">
          <label htmlFor="trend-road">Corridor</label>
          <select id="trend-road" value={roadId} onChange={(event) => setRoadId(event.target.value)}>
            <option value="all">All corridors · network</option>
            {roads.map((road) => (
              <option key={road.road_id} value={road.road_id}>
                {road.road_id} · {road.name}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-bar__group">
          <label>Window</label>
          <Segmented
            ariaLabel="Time window"
            value={days}
            onChange={setDays}
            options={[
              { label: "7 days", value: 7 },
              { label: "14 days", value: 14 },
              { label: "30 days", value: 30 },
            ]}
          />
        </div>
        <div className="filter-bar__group">
          <label>Series</label>
          <Segmented
            ariaLabel="Time series metric"
            value={metric}
            onChange={setMetric}
            options={[
              { label: "Speed", value: "speed" },
              { label: "Volume", value: "volume" },
            ]}
          />
        </div>
        <div className="filter-bar__summary">
          <span>{selectedRoad ? selectedRoad.name : "Network average"}</span>
          <strong>
            {selectedRoad ? `${formatNumber(selectedRoad.speed, 1)} km/h now` : `${formatNumber(network?.avg_speed, 1)} km/h now`}
          </strong>
        </div>
      </section>

      <section className="grid grid--two">
        <ChartCard
          title={metric === "speed" ? "Speed over time" : "Traffic volume over time"}
          subtitle={`${selectedRoad ? selectedRoad.name : "All corridors"} · last ${days} days`}
          action={
            <span className="chip">
              <LineChartIcon size={13} /> {metric === "speed" ? "km/h" : "vehicles/h"}
            </span>
          }
        >
          <div className="chart-wrap chart-wrap--lg">
            {loading ? (
              <CardSkeleton height={300} />
            ) : metric === "speed" ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <defs>
                    <linearGradient id="trend-speed" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={COLORS.cyan} stopOpacity={0.3} />
                      <stop offset="100%" stopColor={COLORS.cyan} stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="timestamp" tickFormatter={days > 2 ? formatShortDate : formatTime} {...axisProps} minTickGap={48} />
                  <YAxis {...axisProps} domain={["auto", "auto"]} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    labelFormatter={(value) => new Date(String(value).replace(" ", "T")).toLocaleString()}
                    formatter={(value: number) => [`${Number(value).toFixed(1)} km/h`, "Speed"]}
                  />
                  {selectedRoad ? (
                    <ReferenceLine
                      y={selectedRoad.free_flow_speed}
                      stroke={COLORS.green}
                      strokeDasharray="4 4"
                      label={{ value: "free flow", fill: COLORS.green, fontSize: 10, position: "insideTopRight" }}
                    />
                  ) : null}
                  <Area type="monotone" dataKey="speed" stroke={COLORS.cyan} strokeWidth={2} fill="url(#trend-speed)" />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="timestamp" tickFormatter={days > 2 ? formatShortDate : formatTime} {...axisProps} minTickGap={48} />
                  <YAxis {...axisProps} tickFormatter={(value) => `${Math.round(value / 1000)}k`} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    labelFormatter={(value) => new Date(String(value).replace(" ", "T")).toLocaleString()}
                    formatter={(value: number) => [`${Number(value).toLocaleString()} veh/h`, "Volume"]}
                  />
                  <Bar dataKey="volume" fill={COLORS.purple} radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>

        <ChartCard
          title="Hour-of-day profile"
          subtitle="Mean speed with the 10th–90th percentile band."
          action={
            <span className="chip">
              <Gauge size={13} /> 24h
            </span>
          }
        >
          <div className="chart-wrap chart-wrap--lg">
            {loading ? (
              <CardSkeleton height={300} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={hourly} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="hour" {...axisProps} tickFormatter={(value) => `${value}:00`} interval={2} />
                  <YAxis {...axisProps} domain={["auto", "auto"]} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    labelFormatter={(value) => `${value}:00`}
                    formatter={(value: number, name: string) => [`${Number(value).toFixed(1)} km/h`, name]}
                  />
                  <Area type="monotone" dataKey="p90" stroke="none" fill={COLORS.cyan} fillOpacity={0.13} name="p90" />
                  <Area type="monotone" dataKey="p10" stroke="none" fill={COLORS.panel} fillOpacity={1} name="p10" />
                  <Line type="monotone" dataKey="speed" stroke={COLORS.cyan} strokeWidth={2.2} dot={false} name="Mean speed" />
                </ComposedChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>
      </section>

      <section className="grid grid--three">
        <ChartCard
          title="Day-of-week pattern"
          subtitle="Average speed by weekday."
          action={
            <span className="chip">
              <CalendarDays size={13} /> Weekly
            </span>
          }
        >
          <div className="chart-wrap chart-wrap--sm">
            {loading ? (
              <CardSkeleton height={220} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={daily} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="day_name" {...axisProps} />
                  <YAxis {...axisProps} domain={["dataMin - 1", "dataMax + 1"]} tickFormatter={(value) => `${Math.round(Number(value))}`} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value: number) => [`${Number(value).toFixed(1)} km/h`, "Speed"]}
                  />
                  <Line
                    type="monotone"
                    dataKey="speed"
                    stroke={COLORS.cyan}
                    strokeWidth={2.4}
                    dot={{ r: 3.2, fill: COLORS.cyan, strokeWidth: 0 }}
                    activeDot={{ r: 5 }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>

        <ChartCard
          title="Weather impact"
          subtitle="Average speed by weather state."
          action={
            <span className="chip">
              <CloudRain size={13} /> Conditions
            </span>
          }
        >
          <div className="chart-wrap chart-wrap--sm">
            {loading ? (
              <CardSkeleton height={220} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={weather} layout="vertical" margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                  <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" {...axisProps} domain={[0, "auto"]} />
                  <YAxis type="category" dataKey="weather" width={74} {...axisProps} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value: number) => [`${Number(value).toFixed(1)} km/h`, "Speed"]}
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

        <div className="card heatmap-card">
          <header className="chart-card__head">
            <div>
              <h3>Hour × day heatmap</h3>
              <p>Average speed. Red is slower, cyan is faster.</p>
            </div>
            <Grid3X3 size={18} className="muted-icon" />
          </header>
          {loading ? (
            <CardSkeleton height={220} />
          ) : (
            <>
              <div className="heatmap-scroll">
                <div className="heatmap">
                  <div className="heatmap__corner" />
                  {Array.from({ length: 24 }, (_, hour) => (
                    <div key={`h-${hour}`} className="heatmap__hour">
                      {hour % 3 === 0 ? `${hour}` : ""}
                    </div>
                  ))}
                  {heatmap.map((row, dayIndex) => (
                    <div key={`row-${dayIndex}`} className="heatmap__row">
                      <div className="heatmap__day">{DAYS[dayIndex]}</div>
                      {row.map((value, hour) => (
                        <div
                          key={`${dayIndex}-${hour}`}
                          className="heatmap__cell"
                          style={{ background: heatColor(value, heatMin, heatMax) }}
                          title={`${DAYS[dayIndex]} ${String(hour).padStart(2, "0")}:00 · ${value === null ? "no data" : `${value.toFixed(1)} km/h`}`}
                        />
                      ))}
                    </div>
                  ))}
                </div>
              </div>
              <div className="heatmap-legend">
                <span>Slower</span>
                <div className="heatmap-legend__bar" />
                <span>Faster</span>
              </div>
            </>
          )}
        </div>
      </section>

      <section className="card road-table-card">
        <header className="chart-card__head">
          <div>
            <h3>Corridor comparison</h3>
            <p>Latest status across the network. Select a row to filter the charts.</p>
          </div>
          <span className="chip">
            <RouteIcon size={13} /> {roads.length} corridors
          </span>
        </header>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Corridor</th>
                <th>Type</th>
                <th>Speed</th>
                <th>Volume</th>
                <th>Status</th>
                <th>1h change</th>
                <th>24h</th>
              </tr>
            </thead>
            <tbody>
              <tr className={roadId === "all" ? "is-selected" : ""} onClick={() => setRoadId("all")}>
                <td>
                  <strong>All corridors</strong>
                  <span className="table-sub">Network average</span>
                </td>
                <td>Mixed</td>
                <td>{formatNumber(network?.avg_speed, 1)} km/h</td>
                <td>{formatNumber(network?.avg_volume)}</td>
                <td>
                  <span className="badge badge--moderate badge--sm">
                    <span className="badge__dot" /> {formatPct(network?.heavy_share)} heavy
                  </span>
                </td>
                <td>—</td>
                <td>—</td>
              </tr>
              {sortedRoads.map((road) => (
                <tr
                  key={road.road_id}
                  className={roadId === road.road_id ? "is-selected" : ""}
                  onClick={() => setRoadId(road.road_id)}
                >
                  <td>
                    <strong>
                      {road.road_id} · {road.name}
                    </strong>
                    <span className="table-sub">{road.corridor}</span>
                  </td>
                  <td>{road.road_type}</td>
                  <td>{formatNumber(road.speed, 1)} km/h</td>
                  <td>{formatNumber(road.volume)}</td>
                  <td>
                    <CongestionBadge level={road.congestion} size="sm" />
                  </td>
                  <td>
                    <TrendPill value={road.change_1h} />
                  </td>
                  <td>
                    <Sparkline values={road.sparkline} color={congestionColor(road.congestion)} width={64} height={20} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <p className="page-note">
        <ThermometerSun size={14} /> Profile charts use the full 30-week window. The time series follows the selected
        window. Speed is observed or short-gap-filled for charts only.
      </p>
    </div>
  );
}

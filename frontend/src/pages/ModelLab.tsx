import { Fragment, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  BarChart3,
  Beaker,
  BookOpen,
  CheckCircle2,
  Database,
  FlaskConical,
  Gauge,
  GitBranch,
  Grid3X3,
  Image as ImageIcon,
  Layers,
  Microscope,
  Route as RouteIcon,
  ShieldCheck,
  Target,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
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
  HelpTip,
  Segmented,
  Skeleton,
  axisProps,
  congestionColor,
  formatNumber,
  formatPct,
  tooltipStyle,
} from "../components/ui";
import type { Metrics } from "../types";

const MODEL_ORDER = ["xgboost", "random_forest", "harmonic_ridge", "ar_ridge", "seasonal_naive"];
const MODEL_LABELS: Record<string, string> = {
  xgboost: "XGBoost",
  random_forest: "Random Forest",
  harmonic_ridge: "Harmonic Ridge",
  ar_ridge: "AR-Lag Ridge",
  seasonal_naive: "Seasonal Naive",
};
const MODEL_COLORS: Record<string, string> = {
  xgboost: COLORS.cyan,
  random_forest: COLORS.green,
  harmonic_ridge: COLORS.purple,
  ar_ridge: COLORS.amber,
  seasonal_naive: COLORS.muted,
};
const TABS = [
  { key: "overview", label: "Overview", icon: BarChart3 },
  { key: "generalization", label: "Generalization", icon: GitBranch },
  { key: "diagnostics", label: "Diagnostics", icon: Microscope },
  { key: "artifacts", label: "Artifacts", icon: ImageIcon },
];

function metric(model: any, path: string[]): number | null {
  let value = model;
  for (const key of path) {
    value = value?.[key];
  }
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function deltaPct(base: number | null, value: number | null): string {
  if (base === null || value === null || base === 0) return "—";
  const change = ((value - base) / base) * 100;
  return `${change >= 0 ? "+" : ""}${change.toFixed(1)}% vs seen time`;
}

export default function ModelLab() {
  const { modelInfo } = useAppData();
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [horizon, setHorizon] = useState(1);
  const [tab, setTab] = useState("overview");
  const [importanceModel, setImportanceModel] = useState<"xgboost" | "random_forest">("xgboost");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .metrics()
      .then((data) => {
        if (active) setMetrics(data);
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

  const modelData = metrics?.models?.[String(horizon)] ?? {};
  const classes = metrics?.classes ?? ["Free Flow", "Moderate", "Heavy", "Severe"];
  const xgb = modelData.xgboost;
  const rf = modelData.random_forest;
  const generalization = metrics?.generalization ?? {};
  const unseen = generalization.unseen_roads ?? {};
  const diagnostics = metrics?.diagnostics ?? {};
  const calibration = metrics?.calibration ?? modelInfo?.calibration;
  const missingness = metrics?.missingness ?? {};
  const cleaning = metrics?.cleaning ?? {};
  const training = metrics?.training ?? modelInfo?.training ?? {};
  const rolling = generalization.rolling ?? {};
  const rollingPrimary = rolling["1"] ?? rolling[1] ?? null;
  const rollingFolds = rollingPrimary?.folds ?? [];
  const rollingSummary = rollingPrimary?.summary ?? null;
  const classChecks = generalization.class_imbalance ?? null;
  const thresholdChecks = generalization.threshold_tuning ?? null;
  const rationale = metrics?.served_model_rationale ?? modelInfo?.served_model_rationale ?? null;

  const modelRows = useMemo(
    () =>
      MODEL_ORDER.filter((name) => modelData[name]).map((name) => ({
        name,
        label: MODEL_LABELS[name],
        color: MODEL_COLORS[name],
        ...modelData[name],
      })),
    [modelData],
  );

  const best = useMemo(() => {
    if (!modelRows.length) return null;
    return [...modelRows].sort((a, b) => a.regression.mae - b.regression.mae)[0];
  }, [modelRows]);

  const importance = useMemo(() => {
    const model = modelData[importanceModel];
    return (model?.feature_importance ?? []).slice(0, 12);
  }, [modelData, importanceModel]);

  const confusion = useMemo(() => {
    const matrix = xgb?.classification?.confusion_matrix ?? [];
    const max = Math.max(1, ...matrix.flat());
    return { matrix, max };
  }, [xgb]);

  const genRows = useMemo(() => {
    const seen = metric(generalization.seen_time?.xgboost, ["regression", "mae"]);
    const unseenTime = metric(generalization.unseen_time?.xgboost, ["regression", "mae"]);
    const warm = metric(unseen.warm?.xgboost, ["regression", "mae"]);
    const cold = metric(unseen.cold?.xgboost, ["regression", "mae"]);
    return [
      { name: "Seen time", value: seen, color: COLORS.green, caption: "Random row split" },
      { name: "Unseen time", value: unseenTime, color: COLORS.cyan, caption: "Chronological test" },
      { name: "Unseen roads · warm", value: warm, color: COLORS.amber, caption: "Own history" },
      { name: "Unseen roads · cold", value: cold, color: COLORS.red, caption: "No history" },
    ];
  }, [generalization, unseen]);

  const genTable = useMemo(() => {
    const rows = [
      { name: "Seen time · random split", source: generalization.seen_time?.xgboost, tag: "Random 70/15/15" },
      { name: "Unseen time · chronological", source: generalization.unseen_time?.xgboost, tag: "Final 15%" },
      { name: "Unseen roads · seen time", source: unseen.seen_time?.xgboost, tag: "Held-out roads" },
      { name: "Unseen roads · warm history", source: unseen.warm?.xgboost, tag: "Own lags" },
      { name: "Unseen roads · cold start", source: unseen.cold?.xgboost, tag: "No lags" },
    ];
    return rows.map((row) => ({
      ...row,
      mae: metric(row.source, ["regression", "mae"]),
      rmse: metric(row.source, ["regression", "rmse"]),
      r2: metric(row.source, ["regression", "r2"]),
      f1: metric(row.source, ["classification", "f1_weighted"]),
    }));
  }, [generalization, unseen]);

  const residuals = diagnostics.residuals ?? [];
  const residualExtent = useMemo(() => {
    if (!residuals.length) return { min: 0, max: 100 };
    const values = residuals.flatMap((row: any) => [row.actual, row.predicted]);
    return { min: Math.min(...values), max: Math.max(...values) };
  }, [residuals]);

  const histogram = useMemo(() => {
    if (!residuals.length) return [];
    const values = residuals.map((row: any) => row.residual);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const width = (max - min) / 18 || 1;
    const bins = Array.from({ length: 18 }, (_, index) => ({
      bin: `${(min + index * width).toFixed(0)}`,
      count: 0,
    }));
    values.forEach((value: number) => {
      const index = Math.min(17, Math.max(0, Math.floor((value - min) / width)));
      bins[index].count += 1;
    });
    return bins;
  }, [residuals]);

  const errorByHour = useMemo(() => {
    if (!residuals.length) return [];
    const groups: Record<number, { sum: number; n: number }> = {};
    residuals.forEach((row: any) => {
      const hour = Number(row.hour);
      groups[hour] = groups[hour] ?? { sum: 0, n: 0 };
      groups[hour].sum += Math.abs(Number(row.residual));
      groups[hour].n += 1;
    });
    return Array.from({ length: 24 }, (_, hour) => ({
      hour,
      mae: groups[hour] ? groups[hour].sum / groups[hour].n : 0,
    }));
  }, [residuals]);

  const calibrationData = useMemo(() => {
    if (!calibration) return [];
    return Array.from({ length: 24 }, (_, hour) => ({
      hour,
      realWeekday: calibration.real_weekday?.[hour],
      syntheticWeekday: calibration.synthetic_weekday?.[hour],
      realWeekend: calibration.real_weekend?.[hour],
      syntheticWeekend: calibration.synthetic_weekend?.[hour],
    }));
  }, [calibration]);

  const missingRows = useMemo(() => {
    const byRoad = missingness.by_road ?? {};
    return Object.entries(byRoad).map(([road, value]: [string, any]) => ({
      road,
      pct: (value.speed_missing_pct ?? 0) * 100,
    }));
  }, [missingness]);

  const perRoadRows = useMemo(() => {
    const perRoad = diagnostics.per_road ?? {};
    return Object.entries(perRoad).map(([road, value]: [string, any]) => ({ road, ...value }));
  }, [diagnostics]);

  if (error) {
    return <ErrorState message={error} onRetry={() => window.location.reload()} />;
  }

  if (loading || !metrics) {
    return (
      <div className="page page--model-lab">
        <div className="lab-tabs">
          {TABS.map((item) => (
            <span key={item.key} className="lab-tab">
              <item.icon size={16} /> {item.label}
            </span>
          ))}
        </div>
        <div className="stat-grid">
          <CardSkeleton height={140} />
          <CardSkeleton height={140} />
          <CardSkeleton height={140} />
          <CardSkeleton height={140} />
        </div>
        <CardSkeleton height={360} />
        <CardSkeleton height={300} />
      </div>
    );
  }

  const xgbMae = metric(xgb, ["regression", "mae"]);
  const xgbR2 = metric(xgb, ["regression", "r2"]);
  const xgbF1 = metric(xgb, ["classification", "f1_weighted"]);
  const seenMae = metric(generalization.seen_time?.xgboost, ["regression", "mae"]);
  const unseenMae = metric(generalization.unseen_time?.xgboost, ["regression", "mae"]);
  const warmMae = metric(unseen.warm?.xgboost, ["regression", "mae"]);
  const coldMae = metric(unseen.cold?.xgboost, ["regression", "mae"]);

  return (
    <div className="page page--model-lab">
      <div className="lab-tabs" role="tablist" aria-label="Model lab sections">
        {TABS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.key}
              type="button"
              role="tab"
              aria-selected={tab === item.key}
              className={tab === item.key ? "lab-tab is-active" : "lab-tab"}
              onClick={() => setTab(item.key)}
            >
              <Icon size={16} /> {item.label}
            </button>
          );
        })}
        <div className="lab-tabs__spacer" />
        {tab !== "generalization" ? (
          <Segmented
            ariaLabel="Evaluation horizon"
            value={horizon}
            onChange={setHorizon}
            options={[
              { label: "1h", value: 1 },
              { label: "3h", value: 3 },
              { label: "6h", value: 6 },
            ]}
          />
        ) : (
          <span className="chip">1h horizon</span>
        )}
      </div>

      {tab === "overview" ? (
        <>
          <section className="stat-grid">
            <div className="stat-card stat-card--green">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <Target size={17} />
                </span>
                <span className="stat-card__label">Best 1h MAE</span>
              </div>
              <div className="stat-card__value stat-card__value--text">{best ? MODEL_LABELS[best.name] : "—"}</div>
              <div className="stat-card__footer">
                <span className="muted">{best ? `${formatNumber(best.regression.mae, 2)} km/h MAE` : "No model"}</span>
              </div>
            </div>
            <div className="stat-card stat-card--cyan">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <Gauge size={17} />
                </span>
                <span className="stat-card__label">XGBoost MAE</span>
              </div>
              <div className="stat-card__value">
                {formatNumber(xgbMae, 2)}
                <span className="stat-card__unit">km/h</span>
              </div>
              <div className="stat-card__footer">
                <span className="muted">Final 15% of the timeline</span>
              </div>
            </div>
            <div className="stat-card stat-card--purple">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <TrendingUp size={17} />
                </span>
                <span className="stat-card__label">R²</span>
              </div>
              <div className="stat-card__value">{formatNumber(xgbR2, 3)}</div>
              <div className="stat-card__footer">
                <span className="muted">Speed regression</span>
              </div>
            </div>
            <div className="stat-card stat-card--amber">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <Layers size={17} />
                </span>
                <span className="stat-card__label">Weighted F1</span>
              </div>
              <div className="stat-card__value">{formatNumber(xgbF1, 3)}</div>
              <div className="stat-card__footer">
                <span className="muted">Four congestion tiers</span>
              </div>
            </div>
          </section>

          <section className="grid grid--two">
            <ChartCard
              title="Model comparison"
              subtitle={`Held-out test metrics at the ${horizon}-hour horizon.`}
              action={<span className="chip">{modelRows.length} models</span>}
            >
              <div className="chart-wrap chart-wrap--sm">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelRows} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="label" {...axisProps} tick={{ fontSize: 10 }} interval={0} />
                    <YAxis {...axisProps} domain={[0, "auto"]} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      formatter={(value: number) => [`${Number(value).toFixed(2)} km/h`, "MAE"]}
                    />
                    <Bar dataKey="regression.mae" name="MAE" radius={[4, 4, 0, 0]}>
                      {modelRows.map((row) => (
                        <Cell key={row.name} fill={row.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <div className="card comparison-table-card">
              <header className="chart-card__head">
                <div>
                  <h3>Metric table</h3>
                  <p>Lower MAE/RMSE is better. Higher R² and F1 are better.</p>
                </div>
                <BarChart3 size={18} className="muted-icon" />
              </header>
              <div className="table-scroll">
                <table className="data-table data-table--compact">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>MAE</th>
                      <th>RMSE</th>
                      <th>R²</th>
                      <th>F1 macro</th>
                      <th>F1 weighted</th>
                    </tr>
                  </thead>
                  <tbody>
                    {modelRows.map((row) => (
                      <tr key={row.name} className={best?.name === row.name ? "is-best" : ""}>
                        <td>
                          <span className="model-dot" style={{ background: row.color }} />
                          <strong>{row.label}</strong>
                          {best?.name === row.name ? <span className="best-chip">best</span> : null}
                        </td>
                        <td>{formatNumber(row.regression.mae, 2)}</td>
                        <td>{formatNumber(row.regression.rmse, 2)}</td>
                        <td>{formatNumber(row.regression.r2, 3)}</td>
                        <td>{formatNumber(row.classification.f1_macro, 3)}</td>
                        <td>{formatNumber(row.classification.f1_weighted, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="table-note">
                Time-series classification metrics come from thresholding predicted speed. XGBoost and Random Forest
                use dedicated classifiers.
              </p>
            </div>
          </section>

          <section className="grid grid--two">
            <div className="card confusion-card">
              <header className="chart-card__head">
                <div>
                  <h3>XGBoost confusion matrix</h3>
                  <p>Rows are actual tiers, columns are predicted tiers.</p>
                </div>
                <Grid3X3 size={18} className="muted-icon" />
              </header>
              {confusion.matrix.length ? (
                <>
                  <div className="confusion">
                    <div className="confusion__corner" />
                    {classes.map((name: string) => (
                      <div key={`col-${name}`} className="confusion__col">
                        {name}
                      </div>
                    ))}
                    {confusion.matrix.map((row: number[], rowIndex: number) => (
                      <Fragment key={`row-${classes[rowIndex]}`}>
                        <div className="confusion__row-label">{classes[rowIndex]}</div>
                        {row.map((value, colIndex) => {
                          const alpha = 0.06 + (value / confusion.max) * 0.74;
                          return (
                            <div
                              key={`${rowIndex}-${colIndex}`}
                              className="confusion__cell"
                              style={{ background: `rgba(37,99,235,${alpha})` }}
                              title={`${classes[rowIndex]} → ${classes[colIndex]}: ${value.toLocaleString()}`}
                            >
                              {value.toLocaleString()}
                            </div>
                          );
                        })}
                      </Fragment>
                    ))}
                  </div>
                  <table className="data-table data-table--compact per-class">
                    <thead>
                      <tr>
                        <th>Tier</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1</th>
                        <th>Support</th>
                      </tr>
                    </thead>
                    <tbody>
                      {classes.map((name: string) => {
                        const row = xgb.classification.per_class[name];
                        return (
                          <tr key={name}>
                            <td>
                              <span className="badge-dot" style={{ background: congestionColor(name) }} />
                              {name}
                            </td>
                            <td>{formatNumber(row.precision, 3)}</td>
                            <td>{formatNumber(row.recall, 3)}</td>
                            <td>{formatNumber(row.f1, 3)}</td>
                            <td>{formatNumber(row.support)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </>
                                ) : (
                    <p className="muted">No confusion matrix for this horizon.</p>
                  )}
                  <p className="table-note">
                    <b>Severe rarity.</b>{" "}
                    {modelData?.severe_note?.note ??
                      "Severe is defined as speed below 18 km/h. Check the support column before you trust its recall."}
                  </p>
                </div>

            <ChartCard
              title="Feature importance"
              subtitle="Grouped one-hot features. Higher is more important."
              action={
                <Segmented
                  ariaLabel="Feature importance model"
                  value={importanceModel}
                  onChange={(value) => setImportanceModel(value as "xgboost" | "random_forest")}
                  options={[
                    { label: "XGB", value: "xgboost" },
                    { label: "RF", value: "random_forest" },
                  ]}
                />
              }
            >
              {importance.length ? (
                <div className="chart-wrap chart-wrap--sm">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={importance} layout="vertical" margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                      <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" horizontal={false} />
                      <XAxis type="number" {...axisProps} />
                      <YAxis type="category" dataKey="feature" width={132} interval={0} {...axisProps} tick={{ fontSize: 10 }} />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(value: number) => [`${(Number(value) * 100).toFixed(2)}%`, "Importance"]}
                      />
                      <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
                        {importance.map((item: any) => (
                          <Cell key={item.feature} fill={importanceModel === "xgboost" ? COLORS.cyan : COLORS.green} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="muted">No feature importance for this model.</p>
              )}
            </ChartCard>
          </section>

          <section className="grid grid--two">
            <div className="card methodology-card">
              <header className="chart-card__head">
                <div>
                  <h3>Methodology</h3>
                  <p>How the evaluation stays honest.</p>
                </div>
                <ShieldCheck size={18} className="muted-icon" />
              </header>
              <ul className="method-list">
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>Chronological split.</b> The first 70% of timestamps train, the next 15% validate and the final
                    15% test.
                  </span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>Rolling origin.</b> Four expanding windows train on the past and test the next block, so the
                    score is not tied to one test slice. Medians are refit inside each fold.
                  </span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>Seen-time comparison.</b> A random 70/15/15 row split shows performance when nearby times were
                    seen during training.
                  </span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>Unseen roads.</b> R03, R08 and R12 are held out. Spatial models exclude road_id and corridor.
                  </span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>Cold start.</b> All lag and rolling features are removed and filled with road-type medians from
                    the training roads.
                  </span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>No target leakage.</b> Lags are shifted by the horizon, rolling windows are applied after the
                    shift, and the target speed is never a feature.
                  </span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>
                    <b>Transparent tiers.</b> Free Flow &gt;35 km/h, Moderate 25–35, Heavy 18–25, Severe &lt;18 km/h
                    speed.
                  </span>
                </li>
              </ul>
            </div>

            <div className="card dataset-card-lab">
              <header className="chart-card__head">
                <div>
                  <h3>Experiment facts</h3>
                  <p>The data and models behind these numbers.</p>
                </div>
                <Database size={18} className="muted-icon" />
              </header>
              <div className="facts-grid">
                <div>
                  <span>Training rows</span>
                  <strong>{formatNumber(training.n_train)}</strong>
                </div>
                <div>
                  <span>Validation rows</span>
                  <strong>{formatNumber(training.n_val)}</strong>
                </div>
                <div>
                  <span>Test rows</span>
                  <strong>{formatNumber(training.n_test)}</strong>
                </div>
                <div>
                  <span>Features</span>
                  <strong>{formatNumber(training.features)}</strong>
                </div>
                <div>
                  <span>Roads</span>
                  <strong>{formatNumber(training.roads)}</strong>
                </div>
                <div>
                  <span>Training time</span>
                  <strong>{formatNumber(training.seconds, 0)}s</strong>
                </div>
              </div>
              <div className="facts-note">
                <FlaskConical size={14} />
                <span>
                  {metrics?.dataset?.calibration_source ?? calibration?.source} ·{" "}
                  {formatNumber(metrics?.dataset?.calibration_rows ?? calibration?.rows)} real observations
                </span>
              </div>
              <div className="facts-note">
                <RouteIcon size={14} />
                <span>
                  Held-out roads: <b>{(unseen.held_out_roads ?? generalization.held_out_roads ?? []).join(", ")}</b>
                </span>
              </div>
            </div>
          </section>
        </>
      ) : null}

      {tab === "generalization" ? (
        <>
          <section className="gen-hero">
            <div>
              <span className="eyebrow">
                <GitBranch size={13} /> Group and time splits
              </span>
              <h2>How far does the model travel?</h2>
              <p>
                Random splits flatter a model because nearby hours leak into both sides. These experiments use a future
                test window and three corridors the model never saw.
              </p>
            </div>
            <div className="gen-hero__badge">
              <ShieldCheck size={18} />
              <span>1h horizon · XGBoost</span>
            </div>
          </section>

          <section className="stat-grid">
            <div className="stat-card stat-card--green">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <CheckCircle2 size={17} />
                </span>
                <span className="stat-card__label">Seen time</span>
              </div>
              <div className="stat-card__value">
                {formatNumber(seenMae, 2)}
                <span className="stat-card__unit">km/h</span>
              </div>
              <div className="stat-card__footer">
                <span className="muted">Random row split reference</span>
              </div>
            </div>
            <div className="stat-card stat-card--cyan">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <TrendingDown size={17} />
                </span>
                <span className="stat-card__label">Unseen time</span>
              </div>
              <div className="stat-card__value">
                {formatNumber(unseenMae, 2)}
                <span className="stat-card__unit">km/h</span>
              </div>
              <div className="stat-card__footer">
                <span className="muted">{deltaPct(seenMae, unseenMae)}</span>
              </div>
            </div>
            <div className="stat-card stat-card--amber">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <RouteIcon size={17} />
                </span>
                <span className="stat-card__label">Unseen roads · warm</span>
              </div>
              <div className="stat-card__value">
                {formatNumber(warmMae, 2)}
                <span className="stat-card__unit">km/h</span>
              </div>
              <div className="stat-card__footer">
                <span className="muted">{deltaPct(seenMae, warmMae)}</span>
              </div>
            </div>
            <div className="stat-card stat-card--red">
              <div className="stat-card__top">
                <span className="stat-card__icon">
                  <AlertTriangle size={17} />
                </span>
                <span className="stat-card__label">Unseen roads · cold</span>
              </div>
              <div className="stat-card__value">
                {formatNumber(coldMae, 2)}
                <span className="stat-card__unit">km/h</span>
              </div>
              <div className="stat-card__footer">
                <span className="muted">{deltaPct(seenMae, coldMae)}</span>
              </div>
            </div>
          </section>

          <section className="grid grid--two">
            <ChartCard title="Error by generalization scenario" subtitle="XGBoost mean absolute error on each test set.">
              <div className="chart-wrap chart-wrap--sm">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={genRows} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" {...axisProps} tick={{ fontSize: 10 }} interval={0} />
                    <YAxis {...axisProps} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      formatter={(value: number) => [`${Number(value).toFixed(2)} km/h`, "MAE"]}
                    />
                    <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                      {genRows.map((row) => (
                        <Cell key={row.name} fill={row.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <div className="card gen-table-card">
              <header className="chart-card__head">
                <div>
                  <h3>Split comparison</h3>
                  <p>All rows use the same XGBoost feature schema.</p>
                </div>
                <GitBranch size={18} className="muted-icon" />
              </header>
              <div className="table-scroll">
                <table className="data-table data-table--compact">
                  <thead>
                    <tr>
                      <th>Scenario</th>
                      <th>MAE</th>
                      <th>RMSE</th>
                      <th>R²</th>
                      <th>F1w</th>
                    </tr>
                  </thead>
                  <tbody>
                    {genTable.map((row) => (
                      <tr key={row.name}>
                        <td>
                          <strong>{row.name}</strong>
                          <span className="table-sub">{row.tag}</span>
                        </td>
                        <td>{formatNumber(row.mae, 2)}</td>
                        <td>{formatNumber(row.rmse, 2)}</td>
                        <td>{formatNumber(row.r2, 3)}</td>
                        <td>{formatNumber(row.f1, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          <section className="grid grid--two">
            <ChartCard
              title="Rolling-origin validation"
              subtitle="Expanding training window, four future test blocks, 1h horizon."
              action={
                <span className="chip">
                  MAE {formatNumber(rollingSummary?.mae?.mean, 2)} ± {formatNumber(rollingSummary?.mae?.std, 2)}
                </span>
              }
            >
              {rollingFolds.length ? (
                <div className="chart-wrap chart-wrap--sm">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={rollingFolds.map((fold: any) => ({
                        name: `Fold ${fold.fold}`,
                        mae: fold.regression.mae,
                        f1: fold.classification.f1_macro,
                      }))}
                      margin={{ top: 8, right: 12, left: -18, bottom: 0 }}
                    >
                      <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                      <XAxis dataKey="name" {...axisProps} />
                      <YAxis {...axisProps} domain={["auto", "auto"]} />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(value: number) => [`${Number(value).toFixed(2)} km/h`, "MAE"]}
                      />
                      {rollingSummary?.mae?.mean ? (
                        <ReferenceLine y={rollingSummary.mae.mean} stroke={COLORS.amber} strokeDasharray="4 4" />
                      ) : null}
                      <Line type="monotone" dataKey="mae" stroke={COLORS.cyan} strokeWidth={2} dot={{ r: 3 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="muted">No rolling results yet. Retrain to populate them.</p>
              )}
              <p className="table-note">
                Mean R² {formatNumber(rollingSummary?.r2?.mean, 3)} · mean macro F1{" "}
                {formatNumber(rollingSummary?.f1_macro?.mean, 3)}. Each fold refits its medians from its own training
                rows only.
              </p>
            </ChartCard>

            <div className="card gen-table-card">
              <header className="chart-card__head">
                <div>
                  <h3>Rolling fold detail</h3>
                  <p>Every fold trains on the past and tests the next block.</p>
                </div>
                <Beaker size={18} className="muted-icon" />
              </header>
              <div className="table-scroll">
                <table className="data-table data-table--compact">
                  <thead>
                    <tr>
                      <th>Fold</th>
                      <th>Test block ends</th>
                      <th>Test rows</th>
                      <th>MAE</th>
                      <th>F1 macro</th>
                      <th>Severe recall</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rollingFolds.map((fold: any) => (
                      <tr key={fold.fold}>
                        <td>
                          <strong>Fold {fold.fold}</strong>
                          <span className="table-sub">{String(fold.test_start).slice(0, 10)}</span>
                        </td>
                        <td>{String(fold.test_end).slice(0, 10)}</td>
                        <td>{formatNumber(fold.n_test)}</td>
                        <td>{formatNumber(fold.regression.mae, 2)}</td>
                        <td>{formatNumber(fold.classification.f1_macro, 3)}</td>
                        <td>
                          {formatNumber(fold.classification.per_class?.Severe?.recall, 3)}
                          <span className="table-sub">n={formatNumber(fold.classification.per_class?.Severe?.support)}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          <section className="grid grid--two">
            <div className="card rationale-card">
              <header className="chart-card__head">
                <div>
                  <h3>Why XGBoost is served</h3>
                  <p>One model family for 1h, 3h and 6h. The numbers, not a hunch.</p>
                </div>
                <ShieldCheck size={18} className="muted-icon" />
              </header>
              <div className="table-scroll">
                <table className="data-table data-table--compact">
                  <thead>
                    <tr>
                      <th>Horizon</th>
                      <th>XGBoost MAE</th>
                      <th>AR-Lag MAE</th>
                      <th>Gap</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rationale?.per_horizon ?? []).map((row: any) => (
                      <tr key={row.horizon}>
                        <td>
                          <strong>{row.horizon}h</strong>
                        </td>
                        <td>{formatNumber(row.xgboost_mae, 2)}</td>
                        <td>{formatNumber(row.ar_ridge_mae, 2)}</td>
                        <td className={row.mae_gap < 0 ? "text-warn" : ""}>
                          {row.mae_gap > 0 ? "+" : ""}
                          {formatNumber(row.mae_gap, 2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <ul className="method-list method-list--tight">
                {(rationale?.reasons ?? []).map((reason: string) => (
                  <li key={reason}>
                    <CheckCircle2 size={14} />
                    <span>{reason}</span>
                  </li>
                ))}
              </ul>
              <p className="table-note">{rationale?.note}</p>
            </div>

            <div className="card rationale-card">
              <header className="chart-card__head">
                <div>
                  <h3>Rare-class checks</h3>
                  <p>Severe is rare. These experiments keep test data out of tuning.</p>
                </div>
                <AlertTriangle size={18} className="muted-icon" />
              </header>
              <div className="facts-grid facts-grid--pair">
                <div>
                  <span>Severe recall · default</span>
                  <strong>
                    {formatNumber(classChecks?.baseline?.per_class?.Severe?.recall, 3)}
                    <small> n={formatNumber(classChecks?.baseline?.per_class?.Severe?.support)}</small>
                  </strong>
                </div>
                <div>
                  <span>Severe recall · balanced weights</span>
                  <strong>
                    {formatNumber(classChecks?.balanced_weights?.per_class?.Severe?.recall, 3)}
                    <small> n={formatNumber(classChecks?.balanced_weights?.per_class?.Severe?.support)}</small>
                  </strong>
                </div>
                <div>
                  <span>Tuned Heavy / Severe cutoffs</span>
                  <strong>
                    {formatNumber(thresholdChecks?.selected?.heavy, 2)} /{" "}
                    {formatNumber(thresholdChecks?.selected?.severe, 2)}
                  </strong>
                </div>
                <div>
                  <span>Test macro F1 · tuned</span>
                  <strong>
                    {formatNumber(thresholdChecks?.test?.tuned?.f1_macro, 3)}
                    <small> default {formatNumber(thresholdChecks?.test?.default?.f1_macro, 3)}</small>
                  </strong>
                </div>
              </div>
              <p className="table-note">
                {classChecks?.note} {thresholdChecks?.note}
              </p>
            </div>
          </section>

          <section className="grid grid--two">
            <div className="card gen-table-card">
              <header className="chart-card__head">
                <div>
                  <h3>Held-out corridors</h3>
                  <p>Warm history vs cold start, per unseen road.</p>
                </div>
                <RouteIcon size={18} className="muted-icon" />
              </header>
              <div className="table-scroll">
                <table className="data-table data-table--compact">
                  <thead>
                    <tr>
                      <th>Road</th>
                      <th>Warm MAE</th>
                      <th>Warm F1w</th>
                      <th>Cold MAE</th>
                      <th>Cold F1w</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(unseen.per_road ?? {}).map(([road, value]: [string, any]) => (
                      <tr key={road}>
                        <td>
                          <strong>{road}</strong>
                          <span className="table-sub">held out</span>
                        </td>
                        <td>{formatNumber(value?.warm?.mae, 2)}</td>
                        <td>{formatNumber(value?.warm?.f1_weighted, 3)}</td>
                        <td>{formatNumber(value?.cold?.mae, 2)}</td>
                        <td>{formatNumber(value?.cold?.f1_weighted, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card gen-explainer">
              <header className="chart-card__head">
                <div>
                  <h3>What the gap means</h3>
                  <p>Warm history helps; cold start needs metadata.</p>
                </div>
                <Beaker size={18} className="muted-icon" />
              </header>
              <div className="explainer-block">
                <span className="explainer-block__tag">Warm history</span>
                <p>
                  The held-out road keeps its own lag and rolling features. The model cannot use its road ID, so it
                  must rely on road type, capacity, lanes, free-flow speed and the recent series.
                </p>
              </div>
              <div className="explainer-block">
                <span className="explainer-block__tag">Cold start</span>
                <p>
                  Every history-derived feature is removed and filled with medians from roads of the same type. This is
                  the safe fallback when a new sensor has no history.
                </p>
              </div>
              <div className="explainer-block">
                <span className="explainer-block__tag">Unseen time</span>
                <p>
                  The chronological test uses the final 15% of the timeline. It is the honest estimate for a real
                  future forecast.
                </p>
              </div>
            </div>
          </section>

          <div className="card per-road-card">
            <header className="chart-card__head">
              <div>
                <h3>Per-corridor test error</h3>
                <p>XGBoost on the chronological test window, all seen roads.</p>
              </div>
              <Target size={18} className="muted-icon" />
            </header>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Corridor</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>R²</th>
                    <th>F1 macro</th>
                    <th>F1 weighted</th>
                    <th>Test rows</th>
                  </tr>
                </thead>
                <tbody>
                  {perRoadRows.map((row: any) => (
                    <tr key={row.road}>
                      <td>
                        <strong>{row.road}</strong>
                      </td>
                      <td>{formatNumber(row.mae, 2)}</td>
                      <td>{formatNumber(row.rmse, 2)}</td>
                      <td>{formatNumber(row.r2, 3)}</td>
                      <td>{formatNumber(row.f1_macro, 3)}</td>
                      <td>{formatNumber(row.f1_weighted, 3)}</td>
                      <td>{formatNumber(row.n)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : null}

      {tab === "diagnostics" ? (
        <>
          <section className="grid grid--two">
            <ChartCard
              title="Actual vs predicted speed"
              subtitle="A random sample of held-out test observations."
              action={<span className="chip">{formatNumber(residuals.length)} points</span>}
            >
              <div className="chart-wrap chart-wrap--md">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" />
                    <XAxis type="number" dataKey="actual" name="Actual" domain={[residualExtent.min, residualExtent.max]} {...axisProps} />
                    <YAxis type="number" dataKey="predicted" name="Predicted" domain={[residualExtent.min, residualExtent.max]} {...axisProps} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      formatter={(value: number, name: string) => [`${Number(value).toFixed(1)} km/h`, name]}
                    />
                    <ReferenceLine
                      segment={[
                        { x: residualExtent.min, y: residualExtent.min },
                        { x: residualExtent.max, y: residualExtent.max },
                      ]}
                      stroke={COLORS.amber}
                      strokeDasharray="4 4"
                    />
                    <Scatter data={residuals} fill={COLORS.cyan} fillOpacity={0.45} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <ChartCard title="Residual distribution" subtitle="Actual minus predicted speed (km/h).">
              <div className="chart-wrap chart-wrap--md">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={histogram} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="bin" {...axisProps} />
                    <YAxis {...axisProps} />
                    <Tooltip contentStyle={tooltipStyle} formatter={(value: number) => [value, "Count"]} />
                    <Bar dataKey="count" fill={COLORS.purple} radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          </section>

          <section className="grid grid--two">
            <ChartCard title="Error by hour" subtitle="Mean absolute error across the day.">
              <div className="chart-wrap chart-wrap--sm">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={errorByHour} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="hour" {...axisProps} tickFormatter={(value) => `${value}:00`} interval={3} />
                    <YAxis {...axisProps} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      labelFormatter={(value) => `${value}:00`}
                      formatter={(value: number) => [`${Number(value).toFixed(2)} km/h`, "MAE"]}
                    />
                    <Bar dataKey="mae" fill={COLORS.amber} radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <div className="card missing-card">
              <header className="chart-card__head">
                <div>
                  <h3>Missing observations</h3>
                  <p>Injected outages and dropouts, by corridor.</p>
                </div>
                <AlertTriangle size={18} className="muted-icon" />
              </header>
              <div className="chart-wrap chart-wrap--sm">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={missingRows} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="road" {...axisProps} tick={{ fontSize: 10 }} />
                    <YAxis {...axisProps} tickFormatter={(value) => `${value}%`} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      formatter={(value: number) => [`${Number(value).toFixed(2)}%`, "Missing speed"]}
                    />
                    <Bar dataKey="pct" fill={COLORS.amber} radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="streak-chips">
                <span>{formatNumber(missingness.speed_streak_summary?.count)} streaks</span>
                <span>max {formatNumber(missingness.speed_streak_summary?.max_h)}h</span>
                <span>{formatNumber(missingness.speed_streak_summary?.ge_3h)} ≥ 3h</span>
              </div>
            </div>
          </section>

          <section className="grid grid--two">
            <ChartCard
              title="Real-data calibration"
              subtitle="Real I-94 demand shape vs the simulated network."
              action={<span className="chip">r = {formatNumber(calibration?.correlation_weekday, 3)}</span>}
            >
              <div className="chart-wrap chart-wrap--md">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={calibrationData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="hour" {...axisProps} tickFormatter={(value) => `${value}:00`} interval={2} />
                    <YAxis {...axisProps} />
                    <Tooltip contentStyle={tooltipStyle} labelFormatter={(value) => `${value}:00`} />
                    <Line type="monotone" dataKey="realWeekday" name="Real weekday" stroke={COLORS.amber} strokeWidth={2} dot={false} />
                    <Line
                      type="monotone"
                      dataKey="syntheticWeekday"
                      name="Simulated weekday"
                      stroke={COLORS.cyan}
                      strokeWidth={2}
                      strokeDasharray="5 4"
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="realWeekend"
                      name="Real weekend"
                      stroke={COLORS.amber}
                      strokeOpacity={0.45}
                      strokeWidth={1.3}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="syntheticWeekend"
                      name="Simulated weekend"
                      stroke={COLORS.cyan}
                      strokeOpacity={0.45}
                      strokeWidth={1.3}
                      strokeDasharray="5 4"
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="calibration-stats">
                <span>Weekday r = {formatNumber(calibration?.correlation_weekday, 3)}</span>
                <span>Weekend r = {formatNumber(calibration?.correlation_weekend, 3)}</span>
                <span>Weekday MAE = {formatNumber(calibration?.mae_weekday, 4)}</span>
                <span>Weekend MAE = {formatNumber(calibration?.mae_weekend, 4)}</span>
              </div>
            </ChartCard>

            <div className="card cleaning-card">
              <header className="chart-card__head">
                <div>
                  <h3>Cleaning and leakage controls</h3>
                  <p>What happens to gaps and outliers.</p>
                </div>
                <ShieldCheck size={18} className="muted-icon" />
              </header>
              <ul className="method-list method-list--tight">
                <li>
                  <CheckCircle2 size={15} />
                  <span>{cleaning.methods?.weather ?? "Weather is forward-filled within each road, then median-filled."}</span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>{cleaning.methods?.speed_target ?? "Missing speed is never imputed for training."}</span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>{cleaning.methods?.speed_charts ?? "Charts use a short linear interpolation."}</span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>{cleaning.methods?.lags ?? "Lag features use past-only forward fill and training medians."}</span>
                </li>
                <li>
                  <CheckCircle2 size={15} />
                  <span>{cleaning.methods?.outliers ?? "Glitches outside physical bounds are removed."}</span>
                </li>
              </ul>
              <div className="cleaning-foot">
                <span>Outliers removed</span>
                <strong>
                  {formatNumber((cleaning.outliers_removed?.speed ?? 0) + (cleaning.outliers_removed?.volume ?? 0))}
                </strong>
                <span>Weather rows imputed</span>
                <strong>{formatNumber(cleaning.weather_imputed_rows)}</strong>
              </div>
            </div>
          </section>
        </>
      ) : null}

      {tab === "artifacts" ? (
        <>
          <section className="artifacts-hero">
            <div>
              <span className="eyebrow">
                <ImageIcon size={13} /> Saved artifacts
              </span>
              <h2>Every chart is reproducible.</h2>
              <p>
                The pipeline writes figures to <code>ml/artifacts/figures</code>. The API serves them at{" "}
                <code>/artifacts/figures</code>.
              </p>
            </div>
            <a className="btn btn--ghost btn--sm" href="/artifacts/figures/feature_importance.png" target="_blank" rel="noreferrer">
              Open a figure <ArrowUpRight size={14} />
            </a>
          </section>

          <section className="figure-grid">
            {(modelInfo?.figures ?? []).map((figure) => (
              <a
                key={figure.file}
                className="card figure-card"
                href={`/artifacts/figures/${figure.file}`}
                target="_blank"
                rel="noreferrer"
              >
                <div className="figure-card__image">
                  <img src={`/artifacts/figures/${figure.file}`} alt={figure.title} loading="lazy" />
                </div>
                <div className="figure-card__body">
                  <strong>{figure.title}</strong>
                  <span>{figure.description}</span>
                </div>
              </a>
            ))}
          </section>

          <section className="grid grid--two">
            <div className="card dataset-card-lab">
              <header className="chart-card__head">
                <div>
                  <h3>Dataset card</h3>
                  <p>Reproducible setup and provenance.</p>
                </div>
                <BookOpen size={18} className="muted-icon" />
              </header>
              <div className="facts-grid">
                <div>
                  <span>Rows</span>
                  <strong>{formatNumber(metrics.dataset?.rows)}</strong>
                </div>
                <div>
                  <span>Corridors</span>
                  <strong>{formatNumber(metrics.dataset?.roads)}</strong>
                </div>
                <div>
                  <span>Window</span>
                  <strong className="facts-grid__small">
                    {metrics.dataset?.start?.slice(0, 10)} → {metrics.dataset?.end?.slice(0, 10)}
                  </strong>
                </div>
                <div>
                  <span>Calibration</span>
                  <strong className="facts-grid__small">{metrics.dataset?.calibration_source}</strong>
                </div>
                <div>
                  <span>Missing speed</span>
                  <strong>{formatPct(metrics.dataset?.missing_speed_pct, 2)}</strong>
                </div>
                <div>
                  <span>Outliers</span>
                  <strong>
                    {formatNumber(
                      (metrics.dataset?.outliers_removed?.speed ?? 0) +
                        (metrics.dataset?.outliers_removed?.volume ?? 0),
                    )}
                  </strong>
                </div>
              </div>
              <p className="dataset-lab-note">
                The network is simulated because the public I-94 dataset covers one segment and PeMS needs credentials.
                Demand curves and weather mix are calibrated from real hourly observations. Speed is derived with a BPR
                congestion function.
              </p>
            </div>

            <div className="card reproduce-card">
              <header className="chart-card__head">
                <div>
                  <h3>Reproduce</h3>
                  <p>Run the pipeline and start the app.</p>
                </div>
                <FlaskConical size={18} className="muted-icon" />
              </header>
              <pre className="code-block">
{`# 1. Prepare data (downloads real I-94, calibrates, generates)
python -m data.prepare

# 2. Train, evaluate and save artifacts
python -m ml.train

# 3. API
uvicorn backend.main:app --reload --port 8010

# 4. Web app (new terminal)
cd frontend
npm install
npm run dev`}
              </pre>
              <p className="reproduce-note">
                The API loads models and the feature schema once at startup. The same feature code runs in training and
                serving.
              </p>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}

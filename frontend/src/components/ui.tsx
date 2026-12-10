import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { AlertTriangle, ArrowDownRight, ArrowUpRight, HelpCircle, Minus, RefreshCw } from "lucide-react";
import type { CongestionLevel } from "../types";

export const COLORS = {
  cyan: "#2563eb",
  amber: "#d97706",
  red: "#dc2626",
  green: "#059669",
  purple: "#7c3aed",
  muted: "#64748b",
  grid: "rgba(15,23,42,0.08)",
  panel: "#ffffff",
};

export const tooltipStyle = {
  background: "#ffffff",
  border: "1px solid rgba(15,23,42,0.12)",
  borderRadius: 12,
  color: "#122033",
  fontSize: 12,
  boxShadow: "0 12px 30px rgba(15,23,42,0.12)",
};

export const axisProps = {
  stroke: COLORS.muted,
  fontSize: 11,
  tickLine: false,
  axisLine: false,
};

export function congestionClass(level?: string): string {
  switch (level) {
    case "Free Flow":
      return "free";
    case "Moderate":
      return "moderate";
    case "Heavy":
      return "heavy";
    case "Severe":
      return "severe";
    default:
      return "unknown";
  }
}

export function congestionColor(level?: string): string {
  switch (level) {
    case "Free Flow":
      return COLORS.green;
    case "Moderate":
      return COLORS.amber;
    case "Heavy":
      return COLORS.red;
    case "Severe":
      return "#7c3aed";
    default:
      return COLORS.muted;
  }
}

export function CongestionBadge({ level, size = "md" }: { level?: CongestionLevel | string; size?: "sm" | "md" }) {
  return (
    <span className={`badge badge--${congestionClass(level)} badge--${size}`}>
      <span className="badge__dot" />
      {level ?? "Unknown"}
    </span>
  );
}

export function DataModeBadge({ mode }: { mode: "simulated" | "live" | "forecast" }) {
  const label =
    mode === "live" ? "Live weather" : mode === "forecast" ? "Model forecast" : "Simulated / Calibrated";
  return (
    <span className={`data-badge data-badge--${mode}`}>
      <span className="data-badge__dot" />
      {label}
    </span>
  );
}

export function HelpTip({ text }: { text: string }) {
  return (
    <span className="help-tip" tabIndex={0} aria-label={text}>
      <HelpCircle size={13} />
      <span className="help-tip__bubble">{text}</span>
    </span>
  );
}

export function StatCard({
  icon: Icon,
  label,
  value,
  unit,
  hint,
  tone = "cyan",
  footer,
}: {
  icon: LucideIcon;
  label: string;
  value: string | number;
  unit?: string;
  hint?: string;
  tone?: "cyan" | "amber" | "red" | "green" | "purple";
  footer?: ReactNode;
}) {
  return (
    <div className={`stat-card stat-card--${tone}`}>
      <div className="stat-card__top">
        <span className="stat-card__icon">
          <Icon size={17} />
        </span>
        <span className="stat-card__label">
          {label}
          {hint ? <HelpTip text={hint} /> : null}
        </span>
      </div>
      <div className="stat-card__value">
        {value}
        {unit ? <span className="stat-card__unit">{unit}</span> : null}
      </div>
      {footer ? <div className="stat-card__footer">{footer}</div> : null}
    </div>
  );
}

export function ChartCard({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card chart-card ${className}`}>
      <header className="chart-card__head">
        <div>
          <h3>{title}</h3>
          {subtitle ? <p>{subtitle}</p> : null}
        </div>
        {action}
      </header>
      {children}
    </section>
  );
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: { label: string; value: T }[];
  value: T;
  onChange: (value: T) => void;
  ariaLabel: string;
}) {
  return (
    <div className="segmented" role="group" aria-label={ariaLabel}>
      {options.map((option) => (
        <button
          key={String(option.value)}
          type="button"
          className={option.value === value ? "segmented__item is-active" : "segmented__item"}
          onClick={() => onChange(option.value)}
          aria-pressed={option.value === value}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

export function Switch({
  checked,
  onChange,
  label,
  description,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  description?: string;
}) {
  return (
    <label className="switch-row">
      <span>
        <span className="switch-row__label">{label}</span>
        {description ? <span className="switch-row__description">{description}</span> : null}
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        className={checked ? "switch is-on" : "switch"}
        onClick={() => onChange(!checked)}
      >
        <span className="switch__knob" />
      </button>
    </label>
  );
}

export function Sparkline({
  values,
  color = COLORS.cyan,
  width = 92,
  height = 26,
}: {
  values?: number[];
  color?: string;
  width?: number;
  height?: number;
}) {
  if (!values || values.length < 2) return <span className="sparkline-empty">—</span>;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const points = values
    .map((value, index) => {
      const x = (index / (values.length - 1)) * width;
      const y = height - ((value - min) / span) * (height - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="sparkline" aria-hidden="true">
      <polyline points={points} fill="none" stroke={color} strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

export function TrendPill({ value }: { value?: number }) {
  if (value === undefined || value === null) return <span className="trend-pill trend-pill--flat">—</span>;
  if (value > 1.5) {
    return (
      <span className="trend-pill trend-pill--up">
        <ArrowUpRight size={13} /> +{value.toFixed(1)}
      </span>
    );
  }
  if (value < -1.5) {
    return (
      <span className="trend-pill trend-pill--down">
        <ArrowDownRight size={13} /> {value.toFixed(1)}
      </span>
    );
  }
  return (
    <span className="trend-pill trend-pill--flat">
      <Minus size={13} /> steady
    </span>
  );
}

export function Skeleton({ height = 16, width = "100%", className = "" }: { height?: number | string; width?: number | string; className?: string }) {
  return <div className={`skeleton ${className}`} style={{ height, width }} />;
}

export function CardSkeleton({ height = 220 }: { height?: number }) {
  return (
    <div className="card skeleton-card" style={{ minHeight: height }}>
      <Skeleton width="35%" height={14} />
      <Skeleton width="60%" height={30} />
      <Skeleton width="100%" height={height - 100} />
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="error-state" role="alert">
      <AlertTriangle size={20} />
      <div>
        <strong>Could not load this view</strong>
        <p>{message}</p>
      </div>
      {onRetry ? (
        <button type="button" className="btn btn--ghost btn--sm" onClick={onRetry}>
          <RefreshCw size={14} /> Retry
        </button>
      ) : null}
    </div>
  );
}

export function EmptyState({ title, message }: { title: string; message: string }) {
  return (
    <div className="empty-state">
      <strong>{title}</strong>
      <p>{message}</p>
    </div>
  );
}

export function formatNumber(value?: number | null, digits = 0): string {
  if (value === undefined || value === null || Number.isNaN(value)) return "—";
  return value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function formatPct(value?: number | null, digits = 1): string {
  if (value === undefined || value === null || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatShortDate(value?: string | null): string {
  if (!value) return "—";
  const date = parseNaive(String(value));
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

export function parseNaive(value: string): Date {
  return new Date(value.replace(" ", "T"));
}

export function formatTime(value?: string | null): string {
  if (!value) return "—";
  return parseNaive(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function formatDate(value?: string | null): string {
  if (!value) return "—";
  return parseNaive(value).toLocaleDateString([], { month: "short", day: "numeric" });
}

export function formatDateTime(value?: string | null): string {
  if (!value) return "—";
  return `${formatDate(value)} · ${formatTime(value)}`;
}

export function toInputDateTime(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function addHours(value: string, hours: number): string {
  const date = parseNaive(value);
  date.setHours(date.getHours() + hours);
  return toInputDateTime(date);
}

export function splitInput(value: string): { date: string; time: string } {
  const normalised = value.trim().replace(" ", "T");
  const [date, time = "12:00"] = normalised.split("T");
  return { date: date.slice(0, 10), time: time.slice(0, 5) };
}

export function joinInput(date: string, time: string): string {
  return `${date}T${time.length === 5 ? `${time}:00` : time}`;
}

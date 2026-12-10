import { useState } from "react";
import { ArrowUpRight, MousePointer2 } from "lucide-react";
import type { Road } from "../types";
import { CongestionBadge, Sparkline, TrendPill, congestionColor, formatNumber } from "./ui";

export default function RoadBoard({
  roads,
  selected,
  onSelect,
}: {
  roads: Road[];
  selected?: string;
  onSelect?: (roadId: string) => void;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const active = roads.find((road) => road.road_id === (hovered ?? selected)) ?? null;

  return (
    <div className="road-board">
      <div className="road-board__canvas">
        <svg viewBox="0 0 100 100" className="road-board__svg" role="img" aria-label="Schematic corridor map">
          <defs>
            <pattern id="board-grid" width="5" height="5" patternUnits="userSpaceOnUse">
              <path d="M 5 0 L 0 0 0 5" fill="none" stroke="rgba(37,99,235,0.10)" strokeWidth="0.18" />
            </pattern>
            <filter id="road-glow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="0.7" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
            <linearGradient id="river-fill" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="#bfdbfe" />
              <stop offset="1" stopColor="#dbeafe" />
            </linearGradient>
          </defs>

          <rect width="100" height="100" fill="#f1f6fc" />
          <rect width="100" height="100" fill="url(#board-grid)" />
          <path
            d="M -6 72 C 18 62, 34 80, 54 71 S 84 54, 106 62"
            fill="none"
            stroke="url(#river-fill)"
            strokeWidth="4.2"
            opacity="0.75"
          />
          <rect x="7" y="12" width="15" height="11" rx="2" fill="rgba(5,150,105,0.08)" />
          <rect x="76" y="8" width="17" height="12" rx="2" fill="rgba(5,150,105,0.06)" />
          <rect x="10" y="82" width="18" height="11" rx="2" fill="rgba(5,150,105,0.06)" />
          <text x="14.5" y="18.5" fontSize="1.7" fill="rgba(5,150,105,0.65)">NORTH PARK</text>
          <text x="79" y="14.5" fontSize="1.5" fill="rgba(5,150,105,0.55)">RIDGE</text>

          {roads.map((road) => {
            const isActive = road.road_id === (hovered ?? selected);
            const color = congestionColor(road.congestion);
            const midX = (road.x1 + road.x2) / 2;
            const midY = (road.y1 + road.y2) / 2;
            return (
              <g key={road.road_id}>
                <line
                  x1={road.x1}
                  y1={road.y1}
                  x2={road.x2}
                  y2={road.y2}
                  stroke={color}
                  strokeWidth={0.55 + road.lanes * 0.16}
                  strokeLinecap="round"
                  opacity={isActive ? 1 : 0.82}
                  filter="url(#road-glow)"
                />
                <line
                  x1={road.x1}
                  y1={road.y1}
                  x2={road.x2}
                  y2={road.y2}
                  stroke="transparent"
                  strokeWidth={5}
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() => setHovered(road.road_id)}
                  onMouseLeave={() => setHovered(null)}
                  onClick={() => onSelect?.(road.road_id)}
                >
                  <title>{`${road.name} · ${road.speed ?? "—"} km/h · ${road.congestion ?? "unknown"}`}</title>
                </line>
                {isActive ? (
                  <circle cx={midX} cy={midY} r="2.1" fill="none" stroke="#0f172a" strokeWidth="0.28" opacity="0.75" />
                ) : null}
                <text
                  x={midX}
                  y={midY - 1.4}
                  fontSize="2.05"
                  fill={isActive ? "#0f172a" : "#475569"}
                  textAnchor="middle"
                  paintOrder="stroke"
                  stroke="#f8fbff"
                  strokeWidth="0.75"
                  style={{ pointerEvents: "none", fontWeight: 600 }}
                >
                  {road.road_id}
                </text>
              </g>
            );
          })}

          <g opacity="0.55">
            <path d="M 92 92 L 92 86 L 90.5 88.2 M 92 86 L 93.5 88.2" fill="none" stroke="#64748b" strokeWidth="0.35" />
            <text x="92" y="95" fontSize="1.8" fill="#64748b" textAnchor="middle">N</text>
          </g>
        </svg>

        <div className="road-board__info">
          {active ? (
            <>
              <div className="road-board__info-head">
                <span className="road-board__id">{active.road_id}</span>
                <CongestionBadge level={active.congestion} size="sm" />
              </div>
              <strong>{active.name}</strong>
              <span className="road-board__meta">
                {active.corridor} · {active.road_type} · {active.lanes} lanes
              </span>
              <div className="road-board__metrics">
                <span>
                  <b>{formatNumber(active.speed, 1)}</b> km/h
                </span>
                <TrendPill value={active.change_1h} />
                <Sparkline values={active.sparkline} color={congestionColor(active.congestion)} width={62} height={20} />
              </div>
              <button type="button" className="road-board__link" onClick={() => onSelect?.(active.road_id)}>
                Predict this corridor <ArrowUpRight size={13} />
              </button>
            </>
          ) : (
            <div className="road-board__hint">
              <MousePointer2 size={15} />
              <span>Hover a corridor to inspect it. Click to open the predictor.</span>
            </div>
          )}
        </div>

        <div className="road-board__legend">
          {["Free Flow", "Moderate", "Heavy", "Severe"].map((level) => (
            <span key={level}>
              <i style={{ background: congestionColor(level) }} />
              {level}
            </span>
          ))}
        </div>
      </div>
      <p className="road-board__caption">
        Schematic corridor map. Line colour shows the latest congestion tier; line width reflects lane count.
      </p>
    </div>
  );
}

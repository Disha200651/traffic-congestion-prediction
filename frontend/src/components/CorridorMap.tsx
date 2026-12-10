import { Fragment, useEffect } from "react";
import L from "leaflet";
import {
  CircleMarker,
  MapContainer,
  Polyline,
  Popup,
  TileLayer,
  Tooltip,
  ZoomControl,
  useMap,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";
import type { CongestionLevel, Road, RouteDefinition, RouteEstimate } from "../types";
import { congestionColor, formatNumber } from "./ui";

const LEVELS: { label: string; color: string }[] = [
  { label: "Free Flow >35", color: "#059669" },
  { label: "Moderate 25–35", color: "#d97706" },
  { label: "Heavy 18–25", color: "#dc2626" },
  { label: "Severe <18", color: "#7c3aed" },
];

function pathOf(road: Road): [number, number][] {
  if (road.path && road.path.length > 1) return road.path as [number, number][];
  return [
    [road.lat, road.lon],
    [road.lat + 0.008, road.lon + 0.008],
  ];
}

interface FitBoundsProps {
  roads: Road[];
  routes: RouteDefinition[];
  selectedRoadId?: string;
  selectedRouteId?: string | null;
}

function FitBounds({ roads, routes, selectedRoadId, selectedRouteId }: FitBoundsProps) {
  const map = useMap();

  useEffect(() => {
    let source = roads;
    if (selectedRouteId) {
      const route = routes.find((item) => item.route_id === selectedRouteId);
      if (route) {
        source = roads.filter((road) => route.corridor_ids.includes(road.road_id));
      }
    } else if (selectedRoadId) {
      source = roads.filter((road) => road.road_id === selectedRoadId);
    }
    const points = source.flatMap(pathOf);
    if (!points.length) return;
    map.fitBounds(L.latLngBounds(points), {
      padding: selectedRoadId && !selectedRouteId ? [48, 48] : [28, 28],
      maxZoom: selectedRoadId && !selectedRouteId ? 15 : selectedRouteId ? 14 : 12,
      animate: true,
      duration: 0.45,
    });
  }, [map, roads, routes, selectedRoadId, selectedRouteId]);

  return null;
}

interface CorridorMapProps {
  roads: Road[];
  routes?: RouteDefinition[];
  selectedRoadId?: string;
  selectedRouteId?: string | null;
  onSelectRoad: (roadId: string) => void;
  height?: number;
  speedMode?: "now" | "predicted";
  onSpeedModeChange?: (mode: "now" | "predicted") => void;
  predictedByRoad?: Record<string, { speed?: number; congestion_level?: CongestionLevel }>;
  horizon?: number;
  routeEstimate?: RouteEstimate | null;
}

export default function CorridorMap({
  roads,
  routes = [],
  selectedRoadId,
  selectedRouteId,
  onSelectRoad,
  height = 430,
  speedMode = "now",
  onSpeedModeChange,
  predictedByRoad = {},
  horizon = 1,
  routeEstimate = null,
}: CorridorMapProps) {
  const selectedRoute = routes.find((route) => route.route_id === selectedRouteId) ?? null;
  const routeRoadIds = selectedRoute ? selectedRoute.corridor_ids : [];
  const activeSelection = Boolean(selectedRoadId || selectedRouteId);
  const legById = new Map((routeEstimate?.legs ?? []).map((leg) => [leg.road_id, leg]));
  const osmCount = roads.filter((road) => road.path_source === "osrm-cache").length;

  return (
    <div className="corridor-map-shell" style={{ height }}>
      <MapContainer
        center={[15.36, 75.12]}
        zoom={12}
        minZoom={9}
        maxZoom={18}
        scrollWheelZoom={false}
        zoomControl={false}
        className="corridor-map"
        style={{ height }}
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        <ZoomControl position="bottomright" />
        <FitBounds roads={roads} routes={routes} selectedRoadId={selectedRoadId} selectedRouteId={selectedRouteId} />

        {roads.map((road) => {
          const positions = pathOf(road);
          const selected = road.road_id === selectedRoadId;
          const inRoute = routeRoadIds.includes(road.road_id);

          const predicted = predictedByRoad[road.road_id];
          const displayCongestion: CongestionLevel | undefined =
            speedMode === "predicted"
              ? (predicted?.congestion_level ?? road.congestion)
              : road.congestion;
          const currentSpeed = road.speed;
          const predictedSpeed = predicted?.speed;
          const color = congestionColor(displayCongestion);

          const dimmed = activeSelection && !selected && !inRoute;
          const baseOpacity = selected ? 1 : dimmed ? 0.35 : 0.75;
          const weight = selected ? 7 : 4;
          const casingWeight = selected ? 11 : 6;
          const casingOpacity = selected ? 0.9 : dimmed ? 0.2 : 0.55;

          return (
            <Fragment key={road.road_id}>
              {/* casing */}
              <Polyline
                positions={positions}
                pathOptions={{
                  color: "#ffffff",
                  weight: casingWeight,
                  opacity: casingOpacity,
                  lineCap: "round",
                  lineJoin: "round",
                }}
              />
              {/* glow for selected */}
              {selected ? (
                <Polyline
                  positions={positions}
                  pathOptions={{
                    color,
                    weight: 13,
                    opacity: 0.22,
                    lineCap: "round",
                    lineJoin: "round",
                  }}
                />
              ) : null}
              {/* main line */}
              <Polyline
                positions={positions}
                pathOptions={{
                  color,
                  weight,
                  opacity: baseOpacity,
                  lineCap: "round",
                  lineJoin: "round",
                }}
                eventHandlers={{ click: () => onSelectRoad(road.road_id) }}
              >
                <Tooltip sticky direction="top" offset={[0, -4]}>
                  <div className="map-tooltip">
                    <strong>
                      {road.road_id} • {road.name}
                    </strong>
                    <span>Current: {formatNumber(currentSpeed, 1)} km/h</span>
                    <span>Predicted: {predictedSpeed != null ? `${formatNumber(predictedSpeed, 1)} km/h` : "—"}</span>
                    <span>Status: {displayCongestion ?? "No status"}</span>
                  </div>
                </Tooltip>
                <Popup>
                  <div className="map-popup">
                    <strong>
                      {road.road_id} • {road.name}
                    </strong>
                    <div>Current speed: {formatNumber(currentSpeed, 1)} km/h</div>
                    <div>Predicted speed: {predictedSpeed != null ? `${formatNumber(predictedSpeed, 1)} km/h` : "—"}</div>
                    <div>Congestion: {displayCongestion ?? "—"}</div>
                    <div className="map-popup__meta">
                      {road.segments?.length ?? 0} segments · {road.length_km} km ·{" "}
                      {road.path_source === "osrm-cache" ? "cached OSRM line" : "local OSM fallback line"}
                    </div>
                  </div>
                </Popup>
              </Polyline>

              {/* origin/destination pins for selected corridor */}
              {selected && positions.length > 1 ? (
                <>
                  <CircleMarker
                    center={positions[0]}
                    radius={6}
                    pathOptions={{ color: "#ffffff", weight: 2, fillColor: "#059669", fillOpacity: 1 }}
                  >
                    <Tooltip direction="top">Origin</Tooltip>
                  </CircleMarker>
                  <CircleMarker
                    center={positions[positions.length - 1]}
                    radius={6}
                    pathOptions={{ color: "#ffffff", weight: 2, fillColor: "#dc2626", fillOpacity: 1 }}
                  >
                    <Tooltip direction="top">Destination</Tooltip>
                  </CircleMarker>
                </>
              ) : null}
            </Fragment>
          );
        })}

        {/* selected route highlight */}
        {selectedRoute
          ? routeRoadIds.map((roadId) => {
              const road = roads.find((item) => item.road_id === roadId);
              if (!road) return null;
              const positions = pathOf(road);
              const leg = legById.get(roadId);
              return (
                <Fragment key={`route-${roadId}`}>
                  <Polyline
                    positions={positions}
                    pathOptions={{
                      color: "#ffffff",
                      weight: 12,
                      opacity: 0.85,
                      lineCap: "round",
                      lineJoin: "round",
                    }}
                  />
                  <Polyline
                    positions={positions}
                    pathOptions={{
                      color: selectedRoute.color,
                      weight: 5,
                      opacity: 0.98,
                      dashArray: "8 6",
                      lineCap: "round",
                      lineJoin: "round",
                    }}
                  >
                    {leg ? (
                      <Tooltip sticky direction="top" offset={[0, -6]}>
                        <div className="map-tooltip">
                          <strong>
                            {leg.road_id} · {leg.name}
                          </strong>
                          <span>{formatNumber(leg.distance_km, 2)} km leg</span>
                          <span>
                            {formatNumber(leg.speed, 1)} km/h · {formatNumber(leg.duration_min, 1)} min
                          </span>
                          <span>{leg.segments.length} cached geometry segments</span>
                        </div>
                      </Tooltip>
                    ) : null}
                  </Polyline>
                </Fragment>
              );
            })
          : null}
      </MapContainer>

      {onSpeedModeChange ? (
        <div className="map-speed-toggle" role="group" aria-label="Speed mode">
          <button
            type="button"
            className={speedMode === "now" ? "map-speed-toggle__item is-active" : "map-speed-toggle__item"}
            onClick={() => onSpeedModeChange("now")}
          >
            Now
          </button>
          <button
            type="button"
            className={speedMode === "predicted" ? "map-speed-toggle__item is-active" : "map-speed-toggle__item"}
            onClick={() => onSpeedModeChange("predicted")}
          >
            +{horizon}h
          </button>
        </div>
      ) : null}

      <div className="corridor-map-hint">
        Click a corridor to select it · street-following lines ({osmCount}/{roads.length} from cached OSRM)
      </div>
      <div className="corridor-map-legend" aria-label="Congestion legend">
        {LEVELS.map((level) => (
          <span key={level.label}>
            <i style={{ background: level.color }} />
            {level.label}
          </span>
        ))}
        {selectedRoute ? (
          <span>
            <i style={{ background: selectedRoute.color }} />
            Selected route
          </span>
        ) : null}
      </div>
    </div>
  );
}
import {
  AlertTriangle,
  ArrowRight,
  Info,
  Loader2,
  MapPinned,
  RefreshCw,
  Route as RouteIcon,
} from "lucide-react";
import type { CongestionLevel, Prediction, Road, RouteDefinition, RouteEstimate } from "../types";
import { CongestionBadge, DataModeBadge, congestionColor, formatNumber } from "./ui";
import CorridorMap from "./CorridorMap";

const TIER_ORDER: Record<string, number> = {
  "Free Flow": 0,
  Moderate: 1,
  Heavy: 2,
  Severe: 3,
};

interface MapPanelProps {
  roads: Road[];
  routes: RouteDefinition[];
  selectedRoadId: string;
  selectedRouteId: string | null;
  selectedRoad?: Road;
  result: Prediction | null;
  loading: boolean;
  routeEstimate: RouteEstimate | null;
  routeLoading: boolean;
  routeError: string | null;
  mode: "corridors" | "route";
  onModeChange: (mode: "corridors" | "route") => void;
  speedMode?: "now" | "predicted";
  onSpeedModeChange?: (mode: "now" | "predicted") => void;
  predictedByRoad?: Record<string, { speed?: number; congestion_level?: CongestionLevel }>;
  horizon?: number;
  originId: string;
  destinationId: string;
  onOriginChange: (roadId: string) => void;
  onDestinationChange: (roadId: string) => void;
  onSelectRoad: (roadId: string) => void;
  onSelectRoute: (routeId: string) => void;
  onClearRoute: () => void;
  onRetryRoute: () => void;
  onPredict: () => void;
}

export default function MapPanel({
  roads,
  routes,
  selectedRoadId,
  selectedRouteId,
  selectedRoad,
  result,
  loading,
  routeEstimate,
  routeLoading,
  routeError,
  mode,
  onModeChange,
  speedMode,
  onSpeedModeChange,
  predictedByRoad,
  horizon,
  originId,
  destinationId,
  onOriginChange,
  onDestinationChange,
  onSelectRoad,
  onSelectRoute,
  onClearRoute,
  onRetryRoute,
  onPredict,
}: MapPanelProps) {
  const selectedRoute = routes.find((route) => route.route_id === selectedRouteId) ?? null;
  const estimate =
    routeEstimate &&
    (routeEstimate.route.route_id === selectedRouteId ||
      (selectedRoute &&
        routeEstimate.corridor_ids.join("|") === selectedRoute.corridor_ids.join("|") &&
        routeEstimate.horizon === (horizon ?? routeEstimate.horizon)))
      ? routeEstimate
      : null;
  const legs = estimate
    ? estimate.legs.map((leg) => ({
        road_id: leg.road_id,
        name: leg.name,
        speed: leg.speed,
        tier: leg.congestion_level,
        minutes: leg.duration_min,
        km: leg.distance_km,
      }))
    : [];
  const routeDistance =
    estimate?.distance_km ?? selectedRoute?.distance_km ?? legs.reduce((total, leg) => total + leg.km, 0);
  const routeDuration = estimate?.duration_min ?? legs.reduce((total, leg) => total + leg.minutes, 0);
  const routeAvgSpeed = estimate?.avg_speed ?? (routeDuration > 0 ? (routeDistance / routeDuration) * 60 : 0);
  const routeTier: CongestionLevel | undefined =
    estimate?.congestion_level ??
    (legs.reduce<string | undefined>((worst, leg) => {
      if (!worst) return leg.tier;
      return (TIER_ORDER[leg.tier] ?? 0) > (TIER_ORDER[worst] ?? 0) ? leg.tier : worst;
    }, undefined) as CongestionLevel | undefined);
  const routeWorst = estimate?.worst_leg ?? null;
  const selectedResult = result && result.road_id === selectedRoadId ? result : null;
  const segmentsUsed = estimate?.segments.length ?? 0;

  return (
    <section className="card map-card">
      <header className="map-card__head">
        <div>
          <span className="eyebrow">
            <MapPinned size={13} /> Map &amp; predictor
          </span>
          <h3>Pick a corridor or a sample route</h3>
          <p>Click a colored line to load it in the predictor. Select a route to see each leg.</p>
          <div className="map-card__badges">
            <DataModeBadge mode="simulated" />
            {routeEstimate?.weather_source === "live" ? <DataModeBadge mode="live" /> : null}
            <DataModeBadge mode="forecast" />
          </div>
        </div>
        <div className="map-mode-toggle" role="tablist" aria-label="Map mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "corridors"}
            className={mode === "corridors" ? "map-mode-toggle__item is-active" : "map-mode-toggle__item"}
            onClick={() => onModeChange("corridors")}
          >
            Corridors
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "route"}
            className={mode === "route" ? "map-mode-toggle__item is-active" : "map-mode-toggle__item"}
            onClick={() => onModeChange("route")}
          >
            Route &amp; Duration
          </button>
        </div>
      </header>

      {mode === "route" ? (
        <div className="route-builder">
          <div className="field">
            <label htmlFor="route-origin">Origin</label>
            <select
              id="route-origin"
              value={originId}
              onChange={(event) => onOriginChange(event.target.value)}
            >
              <option value="">Select origin corridor</option>
              {roads.map((road) => (
                <option key={road.road_id} value={road.road_id}>
                  {road.road_id} · {road.name}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="route-destination">Destination</label>
            <select
              id="route-destination"
              value={destinationId}
              onChange={(event) => onDestinationChange(event.target.value)}
            >
              <option value="">Select destination corridor</option>
              {roads.map((road) => (
                <option key={road.road_id} value={road.road_id}>
                  {road.road_id} · {road.name}
                </option>
              ))}
            </select>
          </div>
        </div>
      ) : null}

      <div className="route-pills" role="tablist" aria-label="Sample routes">
          <button
            type="button"
            role="tab"
            aria-selected={!selectedRouteId}
            className={!selectedRouteId ? "route-pill is-active" : "route-pill"}
            onClick={onClearRoute}
          >
            All corridors
          </button>
          {routes.map((route) => (
            <button
              type="button"
              role="tab"
              aria-selected={selectedRouteId === route.route_id}
              className={selectedRouteId === route.route_id ? "route-pill is-active" : "route-pill"}
              key={route.route_id}
              onClick={() => onSelectRoute(route.route_id)}
            >
              {route.name}
            </button>
          ))}
        </div>

      <div className="map-layout">
        <CorridorMap
          roads={roads}
          routes={routes}
          selectedRoadId={selectedRoadId}
          selectedRouteId={selectedRouteId}
          onSelectRoad={onSelectRoad}
          height={430}
          speedMode={speedMode}
          onSpeedModeChange={onSpeedModeChange}
          predictedByRoad={predictedByRoad}
          horizon={horizon}
          routeEstimate={estimate}
        />

        <aside className="map-side" aria-live="polite">
          {selectedRoute ? (
            <>
              <div className="map-side__head">
                <span className="eyebrow">
                  <RouteIcon size={13} /> Selected route
                </span>
                <h3>{selectedRoute.name}</h3>
                <p>{selectedRoute.description}</p>
              </div>

              {routeError ? (
                <p className="map-side__error">
                  <AlertTriangle size={13} /> {routeError}
                </p>
              ) : null}

              {routeLoading && !legs.length ? (
                <p className="map-side__empty">
                  <Loader2 size={13} className="spin" /> Predicting each route leg…
                </p>
              ) : null}

              {legs.length ? (
                <>
                  <div className="route-summary">
                    <div>
                      <span>Predicted speed</span>
                      <strong>{formatNumber(routeAvgSpeed, 1)}</strong>
                      <small>km/h average</small>
                    </div>
                    <div>
                      <span>Travel time</span>
                      <strong>{formatNumber(routeDuration, 0)}</strong>
                      <small>minutes</small>
                    </div>
                    <div>
                      <span>Distance</span>
                      <strong>{formatNumber(routeDistance, 1)}</strong>
                      <small>km</small>
                    </div>
                  </div>

                  <div className="route-summary__tier">
                    <CongestionBadge level={routeTier} size="sm" />
                    <span>
                      {formatNumber(routeAvgSpeed, 1)} km/h against {formatNumber(estimate?.avg_free_flow_speed, 1)} km/h
                      free flow
                    </span>
                  </div>

                  <div className="route-legs">
                    {legs.map((leg) => (
                      <button
                        className="route-leg"
                        key={leg.road_id}
                        type="button"
                        onClick={() => onSelectRoad(leg.road_id)}
                        title={`Open ${leg.name} in the predictor`}
                      >
                        <span className="route-leg__dot" style={{ background: congestionColor(leg.tier) }} />
                        <span className="route-leg__body">
                          <strong>
                            {leg.road_id} · {leg.name}
                          </strong>
                          <small>
                            {formatNumber(leg.speed, 1)} km/h · {leg.tier} · {formatNumber(leg.minutes, 1)} min ·{" "}
                            {formatNumber(leg.km, 1)} km
                          </small>
                        </span>
                        <ArrowRight size={14} />
                      </button>
                    ))}
                  </div>

                  {routeWorst ? (
                    <p className="map-side__note">
                      <AlertTriangle size={13} /> Worst leg: {routeWorst.name} ({routeWorst.congestion_level},{" "}
                      {formatNumber(routeWorst.speed, 1)} km/h).
                    </p>
                  ) : null}
                  {estimate ? (
                    <p className="map-side__method">
                      {segmentsUsed} segments · durations sum segment distance ÷ predicted speed on cached street
                      geometry.
                    </p>
                  ) : null}
                </>
              ) : null}

              <div className="map-side__actions">
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={onRetryRoute}
                  disabled={routeLoading}
                >
                  {routeLoading ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
                  Refresh estimates
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="map-side__head">
                <span className="eyebrow">
                  <MapPinned size={13} /> Selected corridor
                </span>
                <h3>{selectedRoad?.name ?? "Pick a corridor"}</h3>
                <p>
                  {selectedRoad
                    ? `${selectedRoad.road_id} · ${selectedRoad.road_type} · ${selectedRoad.length_km} km`
                    : "Click a colored line on the map to load a corridor."}
                </p>
              </div>

              <div className="map-side__current">
                <div>
                  <span>Current speed</span>
                  <strong>
                    {formatNumber(selectedRoad?.speed, 1)} <small>km/h</small>
                  </strong>
                </div>
                <div>
                  <span>Status now</span>
                  <CongestionBadge level={selectedRoad?.congestion} size="sm" />
                </div>
              </div>

              {selectedResult ? (
                <div className="map-side__prediction">
                  <span className="eyebrow">
                    Prediction · {selectedResult.horizon}h · {selectedResult.model_label}
                  </span>
                  <div className="map-side__big">
                    {formatNumber(selectedResult.speed, 1)} <small>km/h</small>
                  </div>
                  <div className="map-side__row">
                    <CongestionBadge level={selectedResult.congestion_level} size="sm" />
                    <span>{formatNumber(selectedResult.travel_time_min, 0)} min trip</span>
                    <span>{formatNumber(selectedResult.speed_ratio * 100, 0)}% of free flow</span>
                  </div>
                  <p className="map-side__explanation">{selectedResult.explanation}</p>
                  <div className="map-side__factors">
                    {selectedResult.factors.slice(0, 2).map((factor) => (
                      <span key={factor.key}>
                        <b>{factor.label}:</b> {factor.text}
                      </span>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="map-side__empty">
                  <Info size={13} />{" "}
                  {loading
                    ? "Predicting this corridor…"
                    : "Run a prediction to see speed, travel time and the main factors."}
                </p>
              )}

              <button
                type="button"
                className="btn btn--primary btn--block"
                onClick={onPredict}
                disabled={loading}
              >
                {loading ? <Loader2 size={15} className="spin" /> : <ArrowRight size={15} />}
                {loading ? "Predicting…" : "Predict this corridor"}
              </button>
            </>
          )}
        </aside>
      </div>
    </section>
  );
}

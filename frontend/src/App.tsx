import {
  Activity,
  BarChart3,
  FlaskConical,
  MapPinned,
  LayoutDashboard,
  RefreshCw,
  Route,
  Sparkles,
} from "lucide-react";
import { NavLink, Navigate, Route as RouterRoute, Routes, useLocation } from "react-router-dom";
import { useAppData } from "./context";
import { DataModeBadge, formatDateTime, formatNumber } from "./components/ui";
import Overview from "./pages/Overview";
import Predictor from "./pages/Predictor";
import Trends from "./pages/Trends";
import ModelLab from "./pages/ModelLab";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/predictor", label: "Map & Predictor", icon: MapPinned },
  { to: "/trends", label: "Trends", icon: BarChart3 },
  { to: "/model-lab", label: "Model Lab", icon: FlaskConical },
];

const PAGE_META: Record<string, { title: string; subtitle: string }> = {
  "/": { title: "Network overview", subtitle: "Simulated conditions, corridor health and the model at a glance." },
  "/predictor": { title: "Map & predictor", subtitle: "Click a corridor or route, plan a trip and see why congestion is expected." },
  "/trends": { title: "Traffic trends", subtitle: "Explore hours, days, weather and corridor patterns." },
  "/model-lab": { title: "Model lab", subtitle: "Compare models, inspect errors and test generalization." },
};

function Logo() {
  return (
    <div className="logo">
      <span className="logo__mark" aria-hidden="true">
        <span className="logo__light logo__light--red" />
        <span className="logo__light logo__light--amber" />
        <span className="logo__light logo__light--green" />
      </span>
      <span className="logo__text">
        <strong>MERIDIAN</strong>
        <span>FLOW</span>
      </span>
    </div>
  );
}

export default function App() {
  const { modelInfo, loading, error, refresh } = useAppData();
  const location = useLocation();
  const meta = PAGE_META[location.pathname] ?? PAGE_META["/"];
  const latest = modelInfo?.latest_timestamp;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar__brand">
          <Logo />
          <span className="sidebar__tagline">Traffic intelligence lab</span>
        </div>

        <nav className="sidebar__nav" aria-label="Main navigation">
          {NAV.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) => (isActive ? "nav-link is-active" : "nav-link")}
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="sidebar__spacer" />

        <div className="dataset-card">
          <div className="dataset-card__head">
            <span className="live-dot" />
            <span>Simulated network</span>
          </div>
          <div className="dataset-card__row">
            <Route size={14} />
            <span>{modelInfo?.dataset?.roads ?? 14} corridors · 30 weeks</span>
          </div>
          <div className="dataset-card__row">
            <Activity size={14} />
            <span>{formatNumber(modelInfo?.dataset?.rows ?? 70560)} hourly records</span>
          </div>
          <div className="dataset-card__latest">
            <span>Latest observation</span>
            <strong>{latest ? formatDateTime(latest) : loading ? "Loading…" : "—"}</strong>
          </div>
          <p className="dataset-card__note">
            Simulated and calibrated with{" "}
            {modelInfo?.calibration?.rows ? formatNumber(modelInfo.calibration.rows) : "48,204"} real I-94
            observations. No live road sensors or GPS.
          </p>
        </div>

        <div className="sidebar__footer">
          <Sparkles size={13} />
          <span>XGBoost · Random Forest · Time series</span>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="topbar__title">
            <h1>{meta.title}</h1>
            <p>{meta.subtitle}</p>
          </div>
          <div className="topbar__actions">
            <DataModeBadge mode="simulated" />
            <DataModeBadge mode="forecast" />
            <span className="topbar__model">{modelInfo?.served_model ?? "Models loading"}</span>
            <button type="button" className="icon-button" onClick={refresh} aria-label="Refresh data" title="Refresh data">
              <RefreshCw size={16} />
            </button>
          </div>
        </header>

        {error ? (
          <div className="global-error" role="alert">
            <strong>The API is not reachable.</strong>
            <span>{error}</span>
            <button type="button" className="btn btn--ghost btn--sm" onClick={refresh}>
              <RefreshCw size={14} /> Retry
            </button>
          </div>
        ) : null}

        <main className="content">
          <Routes>
            <RouterRoute path="/" element={<Overview />} />
            <RouterRoute path="/predictor" element={<Predictor />} />
            <RouterRoute path="/trends" element={<Trends />} />
            <RouterRoute path="/model-lab" element={<ModelLab />} />
            <RouterRoute path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>

        <footer className="app-footer">
          <span>Meridian Flow · Traffic congestion prediction lab</span>
          <span>Map tiles © OpenStreetMap contributors · Speed uses a BPR function · Tiers use absolute speed (km/h)</span>
        </footer>
      </div>
    </div>
  );
}

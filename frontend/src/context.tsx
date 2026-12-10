import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api } from "./api";
import type { ModelInfo, Overview, Road, RouteDefinition } from "./types";

interface AppData {
  roads: Road[];
  routes: RouteDefinition[];
  network: Overview | null;
  modelInfo: ModelInfo | null;
  loading: boolean;
  error: string | null;
  refresh: () => void;
}

const AppDataContext = createContext<AppData | null>(null);

export function AppDataProvider({ children }: { children: ReactNode }) {
  const [roads, setRoads] = useState<Road[]>([]);
  const [routes, setRoutes] = useState<RouteDefinition[]>([]);
  const [network, setNetwork] = useState<Overview | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  const refresh = useCallback(() => setTick((value) => value + 1), []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    Promise.all([api.corridors(), api.modelInfo()])
      .then(([corridorResponse, info]) => {
        if (!active) return;
        setRoads(corridorResponse.corridors);
        setRoutes(corridorResponse.routes ?? []);
        setNetwork(corridorResponse.network);
        setModelInfo(info);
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
  }, [tick]);

  const value = useMemo(
    () => ({ roads, routes, network, modelInfo, loading, error, refresh }),
    [roads, routes, network, modelInfo, loading, error, refresh],
  );

  return <AppDataContext.Provider value={value}>{children}</AppDataContext.Provider>;
}

export function useAppData(): AppData {
  const value = useContext(AppDataContext);
  if (!value) throw new Error("useAppData must be used inside AppDataProvider");
  return value;
}

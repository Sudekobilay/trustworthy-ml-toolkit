import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { IS_DEMO } from "../config";
import { demoRequest } from "../demo/fixtures";
import { apiRequest, type RequestOptions } from "./client";
import { clearSettings, DEFAULT_SETTINGS, loadSettings, saveSettings, type Settings } from "./settings";

interface SettingsContextValue {
  settings: Settings;
  update: (next: Settings) => void;
  reset: () => void;
  request: <T>(path: string, options?: RequestOptions) => Promise<T>;
}

const SettingsContext = createContext<SettingsContextValue | null>(null);

export function SettingsProvider({ children, initial }: { children: ReactNode; initial?: Settings }) {
  const [settings, setSettings] = useState<Settings>(() => initial ?? loadSettings());

  const update = useCallback((next: Settings) => {
    saveSettings(next);
    setSettings(next);
  }, []);

  const reset = useCallback(() => {
    clearSettings();
    setSettings({ ...DEFAULT_SETTINGS });
  }, []);

  const request = useCallback(
    <T,>(path: string, options?: RequestOptions) =>
      IS_DEMO ? demoRequest<T>(path, options) : apiRequest<T>(settings, path, options),
    [settings],
  );

  const value = useMemo(() => ({ settings, update, reset, request }), [settings, update, reset, request]);
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings(): SettingsContextValue {
  const value = useContext(SettingsContext);
  if (!value) throw new Error("useSettings must be used inside SettingsProvider");
  return value;
}

// Connection settings for the console. Stored in sessionStorage only, so keys
// disappear when the browser tab is closed. Intended for local/demo use.

export interface Settings {
  baseUrl: string;
  predictKey: string;
  traceReadKey: string;
  feedbackKey: string;
}

const STORAGE_KEY = "tmlt.console.settings";

// "/api" goes through the Vite dev proxy to http://127.0.0.1:8000.
export const DEFAULT_SETTINGS: Settings = {
  baseUrl: "/api",
  predictKey: "",
  traceReadKey: "",
  feedbackKey: "",
};

export function loadSettings(): Settings {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<Settings>;
    return {
      baseUrl: typeof parsed.baseUrl === "string" && parsed.baseUrl ? parsed.baseUrl : DEFAULT_SETTINGS.baseUrl,
      predictKey: typeof parsed.predictKey === "string" ? parsed.predictKey : "",
      traceReadKey: typeof parsed.traceReadKey === "string" ? parsed.traceReadKey : "",
      feedbackKey: typeof parsed.feedbackKey === "string" ? parsed.feedbackKey : "",
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings: Settings): void {
  window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
}

export function clearSettings(): void {
  window.sessionStorage.removeItem(STORAGE_KEY);
}

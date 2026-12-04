import "@testing-library/jest-dom/vitest";
import { afterEach, vi } from "vitest";
import { cleanup } from "@testing-library/react";

// ECharts needs a real canvas; charts are replaced by a labelled placeholder in tests.
vi.mock("../components/Chart", () => ({
  chartPalette: () => [],
  token: (_: string, fallback: string) => fallback,
  Chart: () => null,
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
});

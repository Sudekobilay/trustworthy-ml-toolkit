import ReactECharts from "echarts-for-react/lib/core";
import * as echarts from "echarts/core";
import { BarChart, LineChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent, MarkLineComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";

echarts.use([BarChart, LineChart, GridComponent, LegendComponent, TooltipComponent, MarkLineComponent, CanvasRenderer]);

/** Reads a design token (src/styles/tokens.css) so canvas charts share the CSS palette. */
export function token(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

export function chartPalette(): string[] {
  return [token("--chart-1", "#1f5bd8"), token("--chart-2", "#0e7c86"), token("--chart-3", "#7a6fb0"), token("--chart-4", "#b07d2b")];
}

function baseTheme(): EChartsOption {
  const axis = token("--chart-axis", "#6b7280");
  const grid = token("--chart-grid", "#e1e4e8");
  const axisStyle = {
    axisLine: { lineStyle: { color: grid } },
    axisTick: { show: false },
    axisLabel: { color: axis, fontSize: 11 },
    splitLine: { lineStyle: { color: grid } },
    nameTextStyle: { color: axis, fontSize: 11 },
  };
  return {
    color: chartPalette(),
    animation: false,
    textStyle: { fontFamily: token("--font-sans", "Inter, sans-serif"), fontSize: 12 },
    tooltip: { borderWidth: 1, textStyle: { fontSize: 12 } },
    legend: { textStyle: { color: axis, fontSize: 11 }, icon: "rect", itemWidth: 10, itemHeight: 10 },
    xAxis: axisStyle,
    yAxis: axisStyle,
  } as EChartsOption;
}

function mergeAxis(base: unknown, axis: unknown): unknown {
  if (Array.isArray(axis)) return axis.map((a) => ({ ...(base as object), ...a }));
  return axis ? { ...(base as object), ...(axis as object) } : undefined;
}

/** ECharts wrapper; `label` describes the chart for screen readers, `summary` is a text alternative. */
export function Chart({
  option,
  label,
  height = 280,
  summary,
}: {
  option: EChartsOption;
  label: string;
  height?: number;
  summary?: string;
}) {
  const theme = baseTheme();
  const merged = {
    ...theme,
    ...option,
    legend: option.legend ? { ...(theme.legend as object), ...(option.legend as object) } : undefined,
    xAxis: mergeAxis(theme.xAxis, option.xAxis),
    yAxis: mergeAxis(theme.yAxis, option.yAxis),
  } as EChartsOption;
  return (
    <figure className="chart" aria-label={label}>
      <ReactECharts echarts={echarts} option={merged} style={{ height, width: "100%" }} notMerge />
      {summary && <figcaption className="sr-only">{summary}</figcaption>}
    </figure>
  );
}

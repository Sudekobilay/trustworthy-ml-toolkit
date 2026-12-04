import type { EChartsOption } from "echarts";
import type { ExplanationResponse } from "../api/types";
import { Chart } from "./Chart";
import { fmtNumber, fmtPercent } from "./format";
import { KeyValue } from "./KeyValue";
import { Unavailable } from "./Status";

function methodLabel(result: ExplanationResponse): string {
  if (result.method === "exact") return "Exact Shapley values";
  if (result.permutations) return `${result.method} (sampled, ${result.permutations} permutations)`;
  return result.method;
}

export function contributionOption(
  series: Array<{ name: string; contributions: Record<string, number> }>,
): EChartsOption {
  const features = Array.from(new Set(series.flatMap((s) => Object.keys(s.contributions))));
  const first = series[0]?.contributions ?? {};
  // Largest absolute contribution on top.
  features.sort((a, b) => Math.abs(first[a] ?? 0) - Math.abs(first[b] ?? 0));
  return {
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    legend: series.length > 1 ? { top: 0 } : undefined,
    grid: { left: 8, right: 24, top: series.length > 1 ? 32 : 8, bottom: 24, containLabel: true },
    xAxis: { type: "value", name: "Δ probability", nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "category", data: features },
    series: series.map((s) => ({
      name: s.name,
      type: "bar",
      barMaxWidth: 14,
      data: features.map((feature) => s.contributions[feature] ?? 0),
    })),
  };
}

export function ContributionView({ result, names }: { result: ExplanationResponse; names?: string[] }) {
  const series = result.explanations.map((e, i) => ({
    name: names?.[i] ?? (result.explanations.length > 1 ? `Record ${i}` : "Contribution"),
    contributions: e.contributions,
  }));
  const featureCount = Object.keys(series[0]?.contributions ?? {}).length;
  return (
    <div className="stack">
      <KeyValue
        rows={[
          ["Method", methodLabel(result)],
          ["Base value", fmtNumber(result.base_value, 4)],
          ...result.explanations.map(
            (e, i) =>
              [
                series.length > 1 ? `Prediction (${series[i].name})` : "Prediction",
                `${fmtPercent(e.prediction)}${e.ood_flagged ? " · OOD flagged" : ""}${
                  e.imputed_features?.length ? ` · imputed: ${e.imputed_features.join(", ")}` : ""
                }`,
              ] as [string, string],
          ),
        ]}
      />
      {result.warning && <Unavailable title="Exact explanation" reason={result.warning} />}
      <Chart
        label="Per-feature contributions to the predicted probability"
        option={contributionOption(series)}
        height={Math.max(220, 22 * featureCount * series.length + 72)}
        summary={series
          .map((s) => `${s.name}: ${Object.entries(s.contributions).map(([k, v]) => `${k} ${fmtNumber(v)}`).join(", ")}`)
          .join(". ")}
      />
      <p className="note">Contributions sum to prediction − base value (probability scale).</p>
    </div>
  );
}


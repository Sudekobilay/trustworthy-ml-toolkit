import type { EChartsOption } from "echarts";
import type { AbstentionPoint, FairnessSummary, SplitMetrics } from "../api/types";
import { Chart } from "./Chart";
import { fmtNumber, fmtPercent, fmtValue } from "./format";
import { Empty, Unavailable } from "./Status";

const METRICS: Array<{ key: keyof SplitMetrics; label: string }> = [
  { key: "count", label: "Count" },
  { key: "positive_rate", label: "Positive rate" },
  { key: "roc_auc", label: "ROC-AUC" },
  { key: "pr_auc", label: "PR-AUC" },
  { key: "brier", label: "Brier" },
  { key: "ece", label: "ECE" },
];

export function MetricsTable({ splits }: { splits: Record<string, SplitMetrics> }) {
  const names = Object.keys(splits);
  if (names.length === 0) return <Empty>The report has no split metrics.</Empty>;
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th scope="col">Split</th>
            {METRICS.map((m) => (
              <th key={m.key} scope="col" className="right">
                {m.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {names.map((name) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              {METRICS.map((m) => (
                <td key={m.key} className="right">
                  {m.key === "count" ? fmtValue(splits[name][m.key]) : fmtNumber(splits[name][m.key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function AbstentionTable({ splits }: { splits: Array<[string, AbstentionPoint[]]> }) {
  return (
    <div className="table-wrap">
      <table className="table compact">
        <caption className="sr-only">Abstention: coverage and accuracy by margin</caption>
        <thead>
          <tr>
            <th scope="col">Split</th>
            <th scope="col" className="right">Abstain margin</th>
            <th scope="col" className="right">Coverage</th>
            <th scope="col" className="right">Accuracy</th>
          </tr>
        </thead>
        <tbody>
          {splits.flatMap(([split, points]) =>
            points.map((p) => (
              <tr key={`${split}-${p.abstain_margin}`}>
                <th scope="row">{split}</th>
                <td className="right">{fmtNumber(p.abstain_margin, 2)}</td>
                <td className="right">{fmtNumber(p.coverage)}</td>
                <td className="right">{fmtNumber(p.accuracy)}</td>
              </tr>
            )),
          )}
        </tbody>
      </table>
    </div>
  );
}

const MITIGATION_NOTE =
  "Measured only. No fairness mitigation is applied by the API; group thresholds exist only as an offline script (examples/fairness_mitigation.py).";

export function FairnessView({ fairness }: { fairness: Record<string, FairnessSummary | null | undefined> }) {
  const entries = Object.entries(fairness).filter((e): e is [string, FairnessSummary] => Boolean(e[1]));
  if (entries.length === 0) return <Unavailable title="Fairness summary" reason="The evaluation report has no fairness section." />;
  return (
    <div className="stack">
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Split</th>
              <th scope="col">Group</th>
              <th scope="col" className="right">Demographic parity gap</th>
              <th scope="col" className="right">Equalized odds gap</th>
              <th scope="col" className="right">FPR gap</th>
              <th scope="col" className="right">FNR gap</th>
              <th scope="col">Excluded (too small)</th>
            </tr>
          </thead>
          <tbody>
            {entries.map(([split, f]) => (
              <tr key={split}>
                <th scope="row">{split}</th>
                <td><code>{f.group ?? "?"}</code></td>
                <td className="right">{fmtNumber(f.demographic_parity_gap)}</td>
                <td className="right">{fmtNumber(f.equalized_odds_gap)}</td>
                <td className="right">{fmtNumber(f.false_positive_rate_gap)}</td>
                <td className="right">{fmtNumber(f.false_negative_rate_gap)}</td>
                <td>{f.excluded_groups == null ? "—" : f.excluded_groups.join(", ") || "none"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {entries.map(([split, f]) => {
        const rates = Object.entries(f.selection_rates ?? {});
        if (rates.length === 0) return null;
        const option: EChartsOption = {
          tooltip: { trigger: "axis", valueFormatter: (v) => fmtPercent(v) },
          grid: { left: 8, right: 16, top: 16, bottom: 8, containLabel: true },
          xAxis: { type: "category", data: rates.map(([g]) => g) },
          yAxis: { type: "value", name: "selection rate", min: 0, max: 1 },
          series: [{ type: "bar", barMaxWidth: 32, data: rates.map(([, v]) => v) }],
        };
        return (
          <div key={split} className="stack-sm">
            <h3>Selection rate by {f.group ?? "group"} · {split}</h3>
            <Chart label={`Selection rate by group, ${split}`} option={option} height={200} summary={rates.map(([g, v]) => `${g}: ${fmtNumber(v)}`).join(", ")} />
          </div>
        );
      })}
      <p className="note">{MITIGATION_NOTE}</p>
    </div>
  );
}

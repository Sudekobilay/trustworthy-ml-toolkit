import { useState, type ReactNode } from "react";
import { AlertTriangle, Check, CheckCircle2, Copy, HelpCircle, MinusCircle, UserRound, XCircle } from "lucide-react";
import type { TrustStatus } from "../api/types";

export type Tone = "neutral" | "success" | "warning" | "critical" | "review" | "action";

export function Badge({ tone = "neutral", icon, children }: { tone?: Tone; icon?: ReactNode; children: ReactNode }) {
  return (
    <span className={`badge tone-${tone}`}>
      {icon}
      {children}
    </span>
  );
}

const DECISIONS: Record<TrustStatus, { label: string; tone: Tone; Icon: typeof Check }> = {
  reliable: { label: "Reliable", tone: "success", Icon: CheckCircle2 },
  uncertain: { label: "Uncertain", tone: "warning", Icon: HelpCircle },
  abstain: { label: "Abstain", tone: "critical", Icon: MinusCircle },
  human_review: { label: "Human review", tone: "review", Icon: UserRound },
};

export function decisionLabel(status: TrustStatus): string {
  return DECISIONS[status]?.label ?? status;
}

/** Trust decision: colour always comes with an icon and a word. */
export function DecisionBadge({ status }: { status: TrustStatus }) {
  const spec = DECISIONS[status];
  if (!spec) return <Badge>{status}</Badge>;
  return (
    <Badge tone={spec.tone} icon={<spec.Icon className="icon" aria-hidden />}>
      {spec.label}
    </Badge>
  );
}

export function OnOff({ on, onLabel = "On", offLabel = "Off" }: { on: boolean; onLabel?: string; offLabel?: string }) {
  return on ? (
    <Badge tone="success" icon={<Check className="icon" aria-hidden />}>
      {onLabel}
    </Badge>
  ) : (
    <Badge icon={<MinusCircle className="icon" aria-hidden />}>{offLabel}</Badge>
  );
}

export function Verified({ value }: { value: boolean | null | undefined }) {
  if (value === true)
    return (
      <Badge tone="success" icon={<CheckCircle2 className="icon" aria-hidden />}>
        verified
      </Badge>
    );
  if (value === false)
    return (
      <Badge tone="critical" icon={<XCircle className="icon" aria-hidden />}>
        not verified
      </Badge>
    );
  return <Badge icon={<AlertTriangle className="icon" aria-hidden />}>not checked</Badge>;
}

export function CopyButton({ value, label }: { value: string; label: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="copy"
      aria-label={`Copy ${label}`}
      title={done ? "Copied" : `Copy ${label}`}
      onClick={(event) => {
        event.stopPropagation();
        void navigator.clipboard?.writeText(value).then(() => setDone(true));
      }}
    >
      {done ? <Check className="icon" aria-hidden /> : <Copy className="icon" aria-hidden />}
    </button>
  );
}

/** Shortened hash or id in mono, full value in the title and a copy button. */
export function Sha({ value, chars = 12, copy = true }: { value: string | null | undefined; chars?: number; copy?: boolean }) {
  if (!value) return <span className="muted">—</span>;
  return (
    <span className="sha">
      <code title={value}>{value.length > chars ? `${value.slice(0, chars)}…` : value}</code>
      {copy && <CopyButton value={value} label="value" />}
    </span>
  );
}

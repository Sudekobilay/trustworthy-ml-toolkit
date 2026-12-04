import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  Boxes,
  CircleDot,
  GitBranch,
  History,
  Info,
  LayoutDashboard,
  Play,
  Settings as SettingsIcon,
  ShieldCheck,
  type LucideIcon,
} from "lucide-react";
import { useHealth, useModelInfo } from "../api/hooks";
import { useSettings } from "../api/SettingsContext";
import { SAVED_EXAMPLES } from "../demo/savedExamples";
import { IS_DEMO } from "../config";
import { Badge } from "./Badges";

interface NavItem {
  to: string;
  label: string;
  Icon: LucideIcon;
}

export const NAV: Array<{ group: string; links: NavItem[] }> = [
  { group: "Overview", links: [{ to: "/", label: "Overview", Icon: LayoutDashboard }] },
  {
    group: "Predictions",
    links: [
      { to: "/predict", label: "Predict", Icon: Play },
      { to: "/predictions", label: "Prediction history", Icon: History },
    ],
  },
  {
    group: "Models",
    links: [
      { to: "/models", label: "Models & evaluation", Icon: Boxes },
      { to: "/runs", label: "Training runs", Icon: GitBranch },
    ],
  },
  { group: "Operations", links: [{ to: "/monitoring", label: "Monitoring", Icon: Activity }] },
  { group: "System", links: [{ to: "/settings", label: "Settings", Icon: SettingsIcon }] },
];

function currentPage(pathname: string): { group: string; label: string } {
  for (const section of NAV) {
    for (const link of section.links) {
      if (link.to === "/" ? pathname === "/" : pathname === link.to || pathname.startsWith(`${link.to}/`)) {
        return { group: section.group, label: link.label };
      }
    }
  }
  return { group: "", label: "Not found" };
}

function ConnectionStatus() {
  const health = useHealth();
  const info = useModelInfo();
  const { settings } = useSettings();
  if (IS_DEMO) {
    return (
      <Badge tone="warning" icon={<Info className="icon" aria-hidden />}>
        Static demo
      </Badge>
    );
  }
  const keys = [settings.predictKey, settings.traceReadKey, settings.feedbackKey].filter(Boolean).length;
  const checked = health.dataUpdatedAt || health.errorUpdatedAt;
  return (
    <>
      {info.data && (
        <span className="small secondary">
          Model <code>{info.data.artifact_id}</code>
        </span>
      )}
      <Badge tone={keys === 0 ? "neutral" : "action"}>Keys {keys}/3</Badge>
      {health.isPending ? (
        <Badge>Checking API…</Badge>
      ) : health.isError ? (
        <Badge tone="critical" icon={<CircleDot className="icon" aria-hidden />}>
          API unreachable
        </Badge>
      ) : (
        <Badge tone="success" icon={<CircleDot className="icon" aria-hidden />}>
          API ready
        </Badge>
      )}
      {checked > 0 && <span className="small muted">checked {new Date(checked).toLocaleTimeString()}</span>}
    </>
  );
}

export function Layout() {
  const { settings } = useSettings();
  const { pathname } = useLocation();
  const page = currentPage(pathname);
  return (
    <div className="shell">
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <aside className="sidebar">
        <div className="brand">
          <ShieldCheck className="icon brand-mark" aria-hidden />
          Trustworthy ML Toolkit
        </div>
        <nav className="nav" aria-label="Main">
          {NAV.map((section) => (
            <div key={section.group} className="nav-group">
              <h2 className="nav-heading">{section.group}</h2>
              <ul>
                {section.links.map(({ to, label, Icon }) => (
                  <li key={to}>
                    <NavLink to={to} end={to === "/"}>
                      <Icon className="icon" aria-hidden />
                      {label}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </nav>
        <div className="sidebar-footer">
          {IS_DEMO ? "Static demo build" : <>API <code>{settings.baseUrl}</code></>}
        </div>
      </aside>
      <div className="main-col">
        <header className="topbar">
          <div className="crumbs">
            {page.group && page.group !== page.label && <span>{page.group} /</span>}
            <strong>{page.label}</strong>
          </div>
          <div className="topbar-status">
            <ConnectionStatus />
          </div>
        </header>
        {IS_DEMO && (
          <div className="banner" role="note">
            <Info className="icon" aria-hidden />
            <span>
              Static demo. Evaluation numbers are the measured UCI Adult results (run <code>tabular_4dlyd8bm</code>).
              Prediction records are sample data, not model output.{" "}
              {SAVED_EXAMPLES
                ? "Predict shows saved examples computed from the real model; live predictions and monitoring need the API."
                : "Predict, explanations and monitoring need the API."}
            </span>
          </div>
        )}
        <main id="main" className="main" tabIndex={-1}>
          <Outlet />
        </main>
      </div>
    </div>
  );
}

import { useState, type ReactElement, type ReactNode } from "react";

export type Tab = "analyze" | "dashboard" | "settings";

type Props = {
  tab: Tab;
  onTab: (tab: Tab) => void;
  apiOk: boolean | null;
  children: ReactNode;
};

function IconOverview() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
      <rect x="3" y="3" width="7" height="9" rx="1.5" />
      <rect x="14" y="3" width="7" height="5" rx="1.5" />
      <rect x="14" y="12" width="7" height="9" rx="1.5" />
      <rect x="3" y="16" width="7" height="5" rx="1.5" />
    </svg>
  );
}

function IconAnalyze() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
      <path d="M9 18V6l12-2v12" />
      <circle cx="6" cy="18" r="3" />
      <circle cx="18" cy="16" r="3" />
    </svg>
  );
}

function IconSettings() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
      <circle cx="12" cy="12" r="3" />
      <path d="M12 3v2M12 19v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M3 12h2M19 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </svg>
  );
}

const MOBILE_TABS: {
  id: Tab;
  label: string;
  title: string;
  Icon: () => ReactElement;
}[] = [
  { id: "dashboard", label: "MIS", title: "MIS overview", Icon: IconOverview },
  { id: "analyze", label: "Re-evaluate", title: "Re-evaluate a call", Icon: IconAnalyze },
  { id: "settings", label: "Settings", title: "Pipeline settings", Icon: IconSettings },
];

export default function Layout({ tab, onTab, apiOk, children }: Props) {
  const [collapsed, setCollapsed] = useState(false);

  const titles: Record<Tab, { eyebrow: string; title: string }> = {
    dashboard: { eyebrow: "Overview", title: "MIS" },
    analyze: { eyebrow: "Workspace", title: "Re-evaluate" },
    settings: { eyebrow: "System", title: "Settings" },
  };
  const quietHeading = tab === "dashboard";

  const apiLabel = apiOk ? "API connected" : apiOk === false ? "API offline" : "Checking…";
  const apiDotClass =
    apiOk ? "status-dot on" : apiOk === false ? "status-dot off" : "status-dot";

  return (
    <div className={`shell ${collapsed ? "shell-collapsed" : ""}`}>
      <aside className="sidebar" aria-label="Primary">
        <div className="sidebar-brand">
          <img
            className="logo-mark"
            src="/brand/bank-alfalah-mark.svg"
            alt=""
            width={36}
            height={36}
            decoding="async"
          />
          {!collapsed ? (
            <div>
              <div className="brand-row">
                <strong className="brand-name">QACE</strong>
              </div>
              <p className="brand-sub">Bank Alfalah</p>
            </div>
          ) : null}
        </div>

        <nav className="sidebar-nav">
          <div className="nav-section-label">{collapsed ? "" : "Workspace"}</div>
          <button
            type="button"
            className={tab === "dashboard" ? "nav-link active" : "nav-link"}
            onClick={() => onTab("dashboard")}
            title="MIS overview"
          >
            <span className="nav-ico">
              <IconOverview />
            </span>
            {!collapsed ? <span className="nav-label">MIS</span> : null}
          </button>
          <button
            type="button"
            className={tab === "analyze" ? "nav-link active" : "nav-link"}
            onClick={() => onTab("analyze")}
            title="Re-evaluate a call"
          >
            <span className="nav-ico">
              <IconAnalyze />
            </span>
            {!collapsed ? <span className="nav-label">Re-evaluate</span> : null}
          </button>

          <div className="nav-section-label">{collapsed ? "" : "System"}</div>
          <button
            type="button"
            className={tab === "settings" ? "nav-link active" : "nav-link"}
            onClick={() => onTab("settings")}
            title="Pipeline settings"
          >
            <span className="nav-ico">
              <IconSettings />
            </span>
            {!collapsed ? <span className="nav-label">Settings</span> : null}
          </button>
        </nav>

        <div className="sidebar-foot">
          {!collapsed ? (
            <div className="env-card">
              <div className="env-row">
                <span className={apiDotClass} />
                <span>{apiLabel}</span>
              </div>
              <div className="env-meta">Bank Alfalah · QACE</div>
            </div>
          ) : (
            <span
              className={`${apiDotClass} center`}
              title={apiOk ? "API connected" : "API offline"}
            />
          )}
          <button
            type="button"
            className="collapse-btn"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand" : "Collapse"}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden>
              <path
                d={collapsed ? "M6 3l5 5-5 5" : "M10 3L5 8l5 5"}
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            {!collapsed ? <span>Collapse</span> : null}
          </button>
        </div>
      </aside>

      <div className="workspace">
        <header className="workspace-bar">
          <div className="mobile-chrome">
            <div className="mobile-topbar">
              <img
                className="mobile-topbar-mark"
                src="/brand/bank-alfalah-mark.svg"
                alt=""
                width={28}
                height={28}
                decoding="async"
              />
              <div className="mobile-topbar-text">
                <strong>QACE</strong>
                <span>Bank Alfalah</span>
              </div>
              <span className={`${apiDotClass} mobile-topbar-status`} title={apiLabel} />
            </div>
            <nav className="mobile-nav" aria-label="Primary mobile">
              {MOBILE_TABS.map(({ id, label, title, Icon }) => (
                <button
                  key={id}
                  type="button"
                  className={tab === id ? "mobile-nav-link active" : "mobile-nav-link"}
                  aria-current={tab === id ? "page" : undefined}
                  title={title}
                  onClick={() => onTab(id)}
                >
                  <span className="nav-ico">
                    <Icon />
                  </span>
                  <span>{label}</span>
                </button>
              ))}
            </nav>
          </div>
          <div className={`workspace-heading${quietHeading ? " quiet" : ""}`}>
            <p className="eyebrow">{titles[tab].eyebrow}</p>
            {!quietHeading ? (
              <h1 className="workspace-title">{titles[tab].title}</h1>
            ) : (
              <h1 className="workspace-title visually-hidden">{titles[tab].title}</h1>
            )}
          </div>
        </header>
        <main className="main">{children}</main>
      </div>
    </div>
  );
}

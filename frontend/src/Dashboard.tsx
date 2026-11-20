import type { ReactNode } from "react";
import AnimatedNumber from "./AnimatedNumber";
import { DONUT, DualScoreChart, MetricBarChart, MetricDonut } from "./charts";
import IconButton, { TrashIcon } from "./IconButton";
import { formatWhen, humanLabel, labelFor } from "./format";
import type { Dashboard as Dash, Option, RunSummary } from "./types";

type Props = {
  data: Dash | null;
  error: string | null;
  /** Bumps on each dashboard refresh so charts remount and re-animate. */
  animKey?: number;
  sttOptions: Option[];
  llmOptions: Option[];
  onOpenRun: (id: string) => void;
  onDeleteRun: (id: string, label?: string) => void;
  selectedId: string | null;
};

function Kpi({
  label,
  value,
  hint,
  tone = "neutral",
  icon,
  suffix = "",
  decimals = 0,
  delay = 0,
}: {
  label: string;
  value: number;
  hint?: string;
  tone?: "neutral" | "brand" | "amber" | "green" | "red" | "blue";
  icon: ReactNode;
  suffix?: string;
  decimals?: number;
  delay?: number;
}) {
  return (
    <div className="kpi card-hover reveal" style={{ animationDelay: `${delay}ms` }}>
      <div className={`kpi-icon ${tone}`}>{icon}</div>
      <span className="kpi-label">{label}</span>
      <strong className="kpi-value num">
        <AnimatedNumber value={value} suffix={suffix} decimals={decimals} />
      </strong>
      {hint ? <em className="kpi-hint">{hint}</em> : null}
    </div>
  );
}

function statusChip(r: RunSummary) {
  if (r.classification === "unable_to_evaluate") return { tone: "bad", label: "Unable" };
  if (r.provisional === false) return { tone: "good", label: "Final" };
  if (r.classification === "pending_review" || r.review_status === "pending_review")
    return { tone: "warn", label: "Pending review" };
  if (r.discrepancy_count && r.discrepancy_count > 0)
    return { tone: "warn", label: r.review_status || "Provisional" };
  return { tone: "default", label: r.review_status || "Provisional" };
}

const I = {
  inbox: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M4 7h16v12H4z" />
      <path d="M4 11h5l1.5 2h3L15 11h5" />
    </svg>
  ),
  check: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <circle cx="12" cy="12" r="9" />
      <path d="m8 12 2.5 2.5L16 9" />
    </svg>
  ),
  alert: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M12 3 2 20h20L12 3z" />
      <path d="M12 10v5M12 17.5v.5" />
    </svg>
  ),
  delta: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M4 19h16M7 16l5-10 5 10" />
    </svg>
  ),
  clock: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </svg>
  ),
  stamp: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M8 14h8v3H8z" />
      <path d="M10 14V9a2 2 0 0 1 4 0v5" />
      <path d="M5 20h14" />
    </svg>
  ),
  gauge: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M4 16a8 8 0 0 1 16 0" />
      <path d="M12 16V9" />
      <path d="m12 9 3 2" />
    </svg>
  ),
};

function downloadMis(format: "csv" | "xlsx") {
  const a = document.createElement("a");
  a.href = `/api/dashboard/mis-export?format=${format}`;
  a.download = "";
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export default function Dashboard({
  data,
  error,
  animKey = 0,
  sttOptions,
  llmOptions,
  onOpenRun,
  onDeleteRun,
  selectedId,
}: Props) {
  if (error) return <p className="error">{error}</p>;
  if (!data) {
    return (
      <div className="insights">
        <div className="skeleton-hero" />
        <div className="kpi-grid">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="skeleton-kpi" />
          ))}
        </div>
      </div>
    );
  }

  const t = data.totals;
  const tat = data.tat;
  const classData = data.classification_breakdown.map((x) => ({
    name: humanLabel(x.label),
    value: x.count,
    pct: x.pct,
  }));
  const catData = data.category_breakdown.map((x) => ({ name: x.label, value: x.count }));
  // Short axis ticks (P1…) — full names in the list under the chart.
  const paramData = data.parameter_discrepancies.map((x, i) => ({
    name: `P${i + 1}`,
    fullName: x.label,
    value: x.count,
  }));
  const statusMix = data.status_mix || [];

  const trend = [...data.recent].slice(0, 8).reverse().map((r, i) => {
    const full =
      (r.call_id && !/\.(mp3|wav|m4a)$/i.test(r.call_id) ? r.call_id : null) ||
      r.source_name ||
      `Sample ${i + 1}`;
    return {
      name: `S${String(i + 1).padStart(2, "0")}`,
      fullName: full.replace(/\.(mp3|wav|m4a|ogg|flac|webm)$/i, ""),
      qacc: r.qacc_overall ?? 0,
      ai: r.ai_overall ?? 0,
    };
  });

  return (
    <div className="insights">
      <section className="hero-panel reveal">
        <div className="hero-inner">
          <div className="hero-brand-row">
            <img
              className="hero-brand-mark"
              src="/brand/bank-alfalah-mark.svg"
              alt=""
              width={28}
              height={28}
              decoding="async"
            />
            <span className="hero-badge">Bank Alfalah · QACE secondary evaluation</span>
          </div>
          <h2 className="hero-title">Score consistency across QACC samples</h2>
          <p className="hero-sub">
            AI re-scores selected calls against approved criteria, flags parameter gaps, and
            proposes revised outcomes for QACE review.
          </p>
          <div className="hero-pills">
            <span className="hero-pill brand">{t.pending_review} pending review</span>
            <span className="hero-pill blue">
              {t.discrepancy_rate_pct.toFixed(1)}% discrepancy rate
            </span>
            {t.unable_to_evaluate > 0 ? (
              <span className="hero-pill amber">{t.unable_to_evaluate} unable to evaluate</span>
            ) : null}
          </div>
        </div>
      </section>

      <div className="kpi-grid">
        <Kpi label="Received" value={t.received} hint="Calls ingested" tone="blue" icon={I.inbox} delay={40} />
        <Kpi label="Evaluated" value={t.evaluated} hint="Scored by AI" tone="green" icon={I.check} delay={80} />
        <Kpi
          label="Unable to evaluate"
          value={t.unable_to_evaluate}
          hint="Exceptions"
          tone="red"
          icon={I.alert}
          delay={120}
        />
        <Kpi
          label="With parameter gaps"
          value={t.with_discrepancies}
          hint="Calls with ≥1 discrepancy"
          tone="amber"
          icon={I.delta}
          delay={160}
        />
        <Kpi
          label="Proposed adjustments"
          value={t.proposed_adjustments}
          hint="Score impact suggested"
          tone="brand"
          icon={I.clock}
          delay={200}
        />
        <Kpi
          label="Confirmed adjustments"
          value={t.confirmed_adjustments}
          hint="Finalized by QACE"
          tone="neutral"
          icon={I.stamp}
          delay={240}
        />
      </div>

      <section className="card mis-ops reveal" style={{ animationDelay: "80ms" }}>
        <div className="card-head mis-ops-head">
          <div className="mis-ops-titles">
            <h2>Turnaround & ops MIS</h2>
            <span>SLA {tat?.sla_minutes ?? 30} min · TAT from run timestamps</span>
          </div>
          <div className="mis-export">
            <button type="button" className="linkish" onClick={() => downloadMis("csv")}>
              Export CSV
            </button>
            <span className="manifest-sep" aria-hidden>
              ·
            </span>
            <button type="button" className="linkish" onClick={() => downloadMis("xlsx")}>
              Export Excel
            </button>
          </div>
        </div>
        <div className="tat-grid">
          <Kpi
            label="Avg TAT"
            value={tat?.avg_seconds != null ? tat.avg_seconds / 60 : 0}
            hint={tat?.avg_label || "No completed runs"}
            tone="blue"
            icon={I.clock}
            suffix=" min"
            decimals={1}
            delay={40}
          />
          <Kpi
            label="Median TAT"
            value={tat?.median_seconds != null ? tat.median_seconds / 60 : 0}
            hint={tat?.median_label || "No completed runs"}
            tone="neutral"
            icon={I.clock}
            suffix=" min"
            decimals={1}
            delay={80}
          />
          <Kpi
            label="Within SLA"
            value={tat?.within_sla_pct ?? 0}
            hint={
              tat
                ? `${tat.within_sla_count}/${tat.sample_count} completed ≤ ${tat.sla_minutes} min`
                : "—"
            }
            tone="green"
            icon={I.gauge}
            suffix="%"
            decimals={1}
            delay={120}
          />
        </div>
        {statusMix.length ? (
          <div className="status-mix">
            <p className="status-mix-label">Processing status mix</p>
            <ul className="status-mix-list">
              {statusMix.map((s) => (
                <li key={s.key || s.label}>
                  <span>{s.label}</span>
                  <em>
                    {s.count} · {s.pct}%
                  </em>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </section>

      <div className="chart-grid">
        <section className="card chart-card reveal" style={{ animationDelay: "120ms" }}>
          <div className="card-head">
            <h2>QACC vs AI (recent)</h2>
            <span>Scores /100 · hover for file</span>
          </div>
          {trend.length ? <DualScoreChart data={trend} /> : <p className="empty">No sessions yet.</p>}
        </section>

        <section className="card chart-card reveal" style={{ animationDelay: "160ms" }}>
          <div className="card-head">
            <h2>Outcomes</h2>
            <span>How re-evaluations were classified</span>
          </div>
          {classData.length ? (
            <div className="outcome-layout">
              <MetricDonut key={`donut-${animKey}`} data={classData} />
              <ul className="legend-list">
                {classData.map((d, i) => (
                  <li key={d.name}>
                    <span className="legend-swatch-row">
                      <i className="legend-swatch" style={{ background: DONUT[i % DONUT.length] }} />
                      {d.name}
                    </span>
                    <em>
                      {d.value}
                      {d.pct != null ? ` · ${d.pct}%` : ""}
                    </em>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="empty">No data.</p>
          )}
        </section>

        <section className="card chart-card reveal" style={{ animationDelay: "200ms" }}>
          <div className="card-head">
            <h2>Call categories</h2>
            <span>Inbound · outbound · online auth</span>
          </div>
          {catData.length ? <MetricBarChart data={catData} /> : <p className="empty">No data.</p>}
        </section>

        <section className="card chart-card reveal" style={{ animationDelay: "240ms" }}>
          <div className="card-head">
            <h2>Parameters with discrepancies</h2>
            <span>Hover a bar for parameter name</span>
          </div>
          {paramData.length ? (
            <MetricBarChart data={paramData} />
          ) : (
            <p className="empty">No discrepancies yet.</p>
          )}
        </section>
      </div>

      <section className="card reveal" style={{ animationDelay: "280ms" }}>
        <div className="card-head">
          <h2>Recent re-evaluations</h2>
          <span>Open a row for parameter detail & review</span>
        </div>
        {data.recent.length === 0 ? (
          <p className="empty">No completed runs yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Call</th>
                  <th>Category</th>
                  <th>Outcome</th>
                  <th>QACC</th>
                  <th>AI</th>
                  <th>Revised</th>
                  <th>Status</th>
                  <th>When</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {data.recent.map((r: RunSummary) => {
                  const chip = statusChip(r);
                  return (
                    <tr
                      key={r.id}
                      className={r.id === selectedId ? "active" : undefined}
                      onClick={() => onOpenRun(r.id)}
                    >
                      <td>
                        <strong>{r.call_id || r.source_name}</strong>
                        <div className="muted-cell">{r.officer_id || "—"}</div>
                      </td>
                      <td>{r.call_category || "—"}</td>
                      <td>
                        <span className="outcome-cell">
                          <span className="outcome-text">
                            {r.classification_label || r.classification || "—"}
                          </span>
                          {r.discrepancy_count ? (
                            <span className="tag warn">{r.discrepancy_count} Δ</span>
                          ) : null}
                        </span>
                      </td>
                      <td className="mono">{r.qacc_overall ?? "—"}</td>
                      <td className="mono">{r.ai_overall ?? "—"}</td>
                      <td className="mono">
                        {r.confirmed_score ?? r.proposed_revised_score ?? "—"}
                      </td>
                      <td>
                        <span className={`chip chip-${chip.tone}`}>{chip.label}</span>
                      </td>
                      <td className="muted-cell">{formatWhen(r.updated_at || r.created_at)}</td>
                      <td className="actions-cell">
                        <IconButton
                          label={`Delete ${r.source_name}`}
                          tone="danger"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeleteRun(r.id, r.source_name);
                          }}
                        >
                          <TrashIcon />
                        </IconButton>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <p className="hint" style={{ marginTop: "0.75rem" }}>
          Active defaults: {labelFor(sttOptions, "whisper")} ·{" "}
          {labelFor(llmOptions, llmOptions[0]?.id)}. Change models in Settings.
        </p>
      </section>
    </div>
  );
}

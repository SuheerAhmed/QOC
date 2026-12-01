import { useState, type ReactNode } from "react";
import { formatWhen, labelFor } from "./format";
import type {
  AiHighlightItem,
  Comparison,
  JobResult,
  Option,
  Reevaluation,
} from "./types";

/** Isolate Latin / bracket tokens so they keep place inside Urdu (RTL) lines. */
const LATIN_OR_MARKER =
  /(\[[^\]]*\]|[A-Za-z][A-Za-z0-9._%+\-/@:]*(?:\s+[A-Za-z][A-Za-z0-9._%+\-/@:]*)*)/g;

function DialogueText({ text }: { text: string }) {
  const lines = text.split("\n");
  return (
    <pre className="dialogue">
      {lines.map((line, li) => {
        const parts = line.split(LATIN_OR_MARKER);
        const hasArabic = /[\u0600-\u06FF]/.test(line);
        return (
          <span key={li} className={hasArabic ? "dialogue-rtl-line" : undefined} dir={hasArabic ? "rtl" : undefined}>
            {parts.map((part, i) => {
              if (!part) return null;
              if (/[A-Za-z]/.test(part) || (part.startsWith("[") && part.endsWith("]"))) {
                return (
                  <bdi key={i} className="dialogue-ltr" dir="ltr">
                    {part}
                  </bdi>
                );
              }
              return <span key={i}>{part}</span>;
            })}
            {li < lines.length - 1 ? "\n" : null}
          </span>
        );
      })}
    </pre>
  );
}

type Props = {
  result: JobResult;
  sttOptions: Option[];
  llmOptions: Option[];
  displayName: string;
  jobId: string;
  onReviewed: (job: unknown) => void;
};

function highlightsFromComparisons(comparisons: Comparison[]) {
  const positive: AiHighlightItem[] = [];
  const negative: AiHighlightItem[] = [];
  for (const c of comparisons) {
    const outcome = (c.ai_outcome || "").trim().toLowerCase();
    const note = (c.explanation || c.evidence || "").trim();
    const item: AiHighlightItem = {
      name: c.name || c.id || "Parameter",
      outcome,
      note: note.length > 160 ? note.slice(0, 157).trimEnd() + "…" : note,
      score: c.ai_score,
      max_points: c.max_points,
    };
    if (outcome === "compliant") positive.push(item);
    else if (outcome === "non_compliant" || outcome === "partial") negative.push(item);
  }
  return { positive: positive.slice(0, 10), negative: negative.slice(0, 10) };
}

function concisePoint(item: AiHighlightItem) {
  const note = (item.note || "").trim();
  const first = note ? note.split(/(?<=[.!?])\s+/)[0] || note : "";
  const body = first || item.name;
  const clipped = body.length > 110 ? body.slice(0, 107).trimEnd() + "…" : body;
  if (first && item.name && !first.toLowerCase().includes(item.name.toLowerCase().slice(0, 12))) {
    return (
      <>
        <strong>{item.name}</strong>
        {" — "}
        {clipped}
      </>
    );
  }
  if (item.name && clipped === item.name) return <strong>{item.name}</strong>;
  if (item.name) {
    return (
      <>
        <strong>{item.name}</strong>
        {" — "}
        {clipped}
      </>
    );
  }
  return clipped;
}

function HighlightColumn({
  title,
  items,
}: {
  title: string;
  items: AiHighlightItem[];
}) {
  if (!items.length) return null;
  return (
    <div className="report-highlight-col">
      <div className="report-highlight-title">{title}</div>
      <ul className="report-highlight-list">
        {items.map((item) => (
          <li key={`${title}-${item.name}`}>{concisePoint(item)}</li>
        ))}
      </ul>
    </div>
  );
}

function Chip({
  children,
  tone = "default",
  title,
}: {
  children: ReactNode;
  tone?: "default" | "good" | "warn" | "bad";
  title?: string;
}) {
  return (
    <span className={`chip chip-${tone}`} title={title}>
      {children}
    </span>
  );
}

function classTone(cls?: string): "default" | "good" | "warn" | "bad" {
  if (cls === "no_discrepancy" || cls === "evaluation_completed") return "good";
  if (cls === "discrepancy_score_impact" || cls === "unable_to_evaluate") return "bad";
  if (cls === "pending_review" || cls === "discrepancy_no_score_impact") return "warn";
  return "default";
}

type CloudRequest = {
  at?: string;
  backend?: string;
  model?: string;
  purpose?: string;
  pii_masking?: boolean;
  messages?: { role: string; content: string }[];
};

type CloudPayloads = {
  logged: boolean;
  pii_masking?: { enabled?: boolean; masked?: Record<string, number> } | null;
  requests: CloudRequest[];
};

const TOKEN_SPLIT = /(\[\[[A-Z]+_\d+\]\])/g;

function Highlighted({ text }: { text: string }) {
  return (
    <>
      {text.split(TOKEN_SPLIT).map((part, i) =>
        /^\[\[[A-Z]+_\d+\]\]$/.test(part) ? (
          <mark key={i} className="pii-token">
            {part}
          </mark>
        ) : (
          part
        )
      )}
    </>
  );
}

function CloudPayloadsCard({ jobId }: { jobId: string }) {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<CloudPayloads | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function load() {
    setBusy(true);
    setErr(null);
    try {
      const res = await fetch(`/api/runs/${jobId}/cloud-payloads`);
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || "Could not load payloads");
      setData(body);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Could not load payloads");
    } finally {
      setBusy(false);
    }
  }

  const masked = data?.pii_masking?.masked || {};
  const maskedTotal = Object.values(masked).reduce((a, b) => a + b, 0);

  return (
    <section className={`card wide-card settings-accordion${open ? " open" : ""}`}>
      <button
        type="button"
        className="settings-accordion-trigger"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="settings-accordion-titles">
          <strong>LLM requests</strong>
          <em>Advanced · debug payloads</em>
        </span>
        <span className="settings-accordion-meta">
          <span className="settings-accordion-pill">Debug</span>
          <span className="settings-accordion-toggle" aria-hidden>
            {open ? "Hide" : "Show"}
          </span>
        </span>
      </button>
      <div className="settings-accordion-panel" aria-hidden={!open}>
        <div className="settings-accordion-body">
          {!data ? (
            <button type="button" className="btn-secondary" disabled={busy} onClick={load}>
              {busy ? "Loading…" : "Show payloads"}
            </button>
          ) : !data.logged ? (
            <p className="empty">None logged for this run.</p>
          ) : (
            <>
              <div className="chip-row">
                <span className={`chip chip-${data.pii_masking?.enabled ? "good" : "bad"}`}>
                  Masking {data.pii_masking?.enabled ? "on" : "off"}
                </span>
                <span className="chip">{data.requests.length} request(s)</span>
                <span className="chip">{maskedTotal} value(s) masked</span>
                {Object.entries(masked).map(([k, v]) => (
                  <span key={k} className="chip">
                    {k} × {v}
                  </span>
                ))}
              </div>
              {data.requests.map((req, i) => {
                const user = (req.messages || []).filter((m) => m.role !== "system");
                const system = (req.messages || []).find((m) => m.role === "system");
                return (
                  <details key={i} className="payload-item">
                    <summary>
                      <strong>
                        #{i + 1} {req.purpose}
                      </strong>{" "}
                      <span className="muted">
                        · {req.model} · {req.at ? new Date(req.at).toLocaleTimeString() : ""}
                      </span>
                    </summary>
                    {user.map((m, j) => (
                      <pre key={j} className="dialogue">
                        <Highlighted text={m.content} />
                      </pre>
                    ))}
                    {system ? (
                      <details className="payload-system">
                        <summary className="muted">System prompt</summary>
                        <pre className="dialogue">{system.content}</pre>
                      </details>
                    ) : null}
                  </details>
                );
              })}
            </>
          )}
          {err ? <p className="error">{err}</p> : null}
        </div>
      </div>
    </section>
  );
}

function Score({ value }: { value?: number | null }) {
  return <strong className="mono">{value == null ? "—" : value}</strong>;
}

export default function CallReport({
  result,
  sttOptions,
  llmOptions,
  displayName,
  jobId,
  onReviewed,
}: Props) {
  const r: Reevaluation = result.reevaluation || {};
  const comparisons: Comparison[] = r.comparisons || [];
  const discs = r.discrepancies || comparisons.filter((c) => c.discrepancy);
  const { positive, negative } = highlightsFromComparisons(comparisons);
  const hasHighlights = positive.length > 0 || negative.length > 0;
  const leadSummary = (r.ai?.summary || "").trim();
  const canReview =
    r.provisional !== false &&
    r.classification !== "unable_to_evaluate" &&
    r.review_status !== "confirmed" &&
    r.review_status !== "rejected" &&
    r.review_status !== "corrected";

  const [reviewer, setReviewer] = useState("qace_reviewer");
  const [reason, setReason] = useState("");
  const [corrected, setCorrected] = useState(
    String(r.proposed_revised_score ?? r.qacc?.overall ?? "")
  );
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [compareOpen, setCompareOpen] = useState(false);

  async function submit(decision: "confirm" | "reject" | "correct") {
    setBusy(true);
    setErr(null);
    try {
      const body: Record<string, unknown> = {
        decision,
        reviewer: reviewer.trim() || "qace_reviewer",
        reason: reason.trim(),
      };
      if (decision === "correct") {
        const n = Number(corrected);
        if (Number.isNaN(n)) throw new Error("Enter a numeric corrected score");
        body.corrected_score = n;
      }
      const res = await fetch(`/api/runs/${jobId}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Review failed");
      onReviewed(data);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Review failed");
    } finally {
      setBusy(false);
    }
  }

  const metaBits = [
    r.provisional === false ? "Final" : "Provisional",
    r.criteria_version ? `Criteria ${r.criteria_version}` : null,
    discs.length
      ? `${discs.length} gap${discs.length === 1 ? "" : "s"}`
      : "No gaps",
  ].filter(Boolean);

  return (
    <div className="report-stack">
      <section
        className="card report-hero reveal"
        style={{ ["--reveal-delay" as string]: "0ms" }}
      >
        <div className="report-hero-top">
          <div className="report-hero-copy">
            <h2>{displayName}</h2>
            <p className="muted">
              {r.call_id || "—"} · {r.officer_name || r.officer_id || "—"}
              {r.officer_name && r.officer_id ? ` (${r.officer_id})` : ""} ·{" "}
              {r.call_category_label || r.call_category || "—"} · {result.turn_count ?? "—"} turns
            </p>
            <div className="report-hero-status">
              <Chip tone={classTone(r.classification)}>
                {r.classification_label || r.classification || "—"}
              </Chip>
              <span className="report-hero-meta">{metaBits.join(" · ")}</span>
            </div>
          </div>
          <div className="score-tiles">
            <div className="score-tile">
              <span>QACC</span>
              <Score value={r.qacc?.overall} />
              <em>/ 100</em>
            </div>
            <div className="score-tile">
              <span>AI</span>
              <Score value={r.ai?.overall} />
              <em>/ 100</em>
            </div>
            <div className="score-tile accent">
              <span>{r.provisional === false ? "Confirmed" : "Proposed"}</span>
              <Score
                value={
                  r.provisional === false ? r.confirmed_score : r.proposed_revised_score
                }
              />
              <em>/ 100</em>
            </div>
          </div>
        </div>

        {r.exception_reason ? <p className="error">{r.exception_reason}</p> : null}

        {hasHighlights ? (
          <div className="report-findings">
            <div className="report-highlights">
              <HighlightColumn title="Positive" items={positive} />
              <HighlightColumn title="Negative" items={negative} />
            </div>
          </div>
        ) : leadSummary ? (
          <div className="report-findings">
            <p className="report-findings-lead">
              {leadSummary.length > 160
                ? leadSummary.slice(0, 157).trimEnd() + "…"
                : leadSummary}
            </p>
          </div>
        ) : null}

        <div className="model-pair model-pair-slim">
          <div>
            <span>STT</span>
            <strong>{labelFor(sttOptions, result.stt_engine)}</strong>
          </div>
          <div>
            <span>LLM</span>
            <strong>{labelFor(llmOptions, result.llm_model)}</strong>
          </div>
          {result.processing_label || result.processing_seconds != null ? (
            <div>
              <span>Time</span>
              <strong>
                {result.processing_label ||
                  `${Math.round(Number(result.processing_seconds))}s`}
              </strong>
            </div>
          ) : null}
        </div>
      </section>

      <div className="report-grid">
        <section
          className={`card wide-card settings-accordion reveal${compareOpen ? " open" : ""}`}
          style={{ ["--reveal-delay" as string]: "80ms" }}
        >
          <button
            type="button"
            className="settings-accordion-trigger"
            aria-expanded={compareOpen}
            onClick={() => setCompareOpen((v) => !v)}
          >
            <span className="settings-accordion-titles">
              <strong>Parameters</strong>
            </span>
            <span className="settings-accordion-meta">
              {comparisons.length ? (
                <span className="settings-accordion-pill">
                  {comparisons.length}
                  {discs.length ? ` · ${discs.length} gaps` : ""}
                </span>
              ) : null}
              <span className="settings-accordion-toggle" aria-hidden>
                {compareOpen ? "Hide" : "Show"}
              </span>
            </span>
          </button>
          <div className="settings-accordion-panel" aria-hidden={!compareOpen}>
            <div className="settings-accordion-body">
              {comparisons.length === 0 ? (
                <p className="empty">No parameter scores available.</p>
              ) : (
                <div className="table-wrap">
                  <table className="data-table compare-table">
                    <thead>
                      <tr>
                        <th>Parameter</th>
                        <th>QACC</th>
                        <th>AI</th>
                        <th>Δ</th>
                        <th>Evidence</th>
                      </tr>
                    </thead>
                    <tbody>
                      {comparisons.map((c) => (
                        <tr key={c.id} className={c.discrepancy ? "row-disc" : undefined}>
                          <td>
                            <strong>{c.name}</strong>
                            <div className="muted-cell">max {c.max_points}</div>
                          </td>
                          <td className="mono">
                            {c.qacc_score ?? "—"}
                            <div className="muted-cell">{c.qacc_outcome || ""}</div>
                          </td>
                          <td className="mono">
                            {c.ai_score ?? "—"}
                            <div className="muted-cell">
                              {c.ai_outcome || ""}
                              {c.ai_confidence != null
                                ? ` · ${Math.round(c.ai_confidence * 100)}%`
                                : ""}
                            </div>
                          </td>
                          <td className="mono">
                            {c.discrepancy ? (
                              <span className="warn-text">
                                {c.score_delta == null
                                  ? "≠"
                                  : c.score_delta > 0
                                    ? `+${c.score_delta}`
                                    : c.score_delta}
                              </span>
                            ) : (
                              <span className="ok-text">✓</span>
                            )}
                          </td>
                          <td>
                            {c.timestamp ? <em className="hint">{c.timestamp} · </em> : null}
                            {c.evidence || c.explanation || "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </section>

        {canReview ? (
          <section
            className="card reveal"
            style={{ ["--reveal-delay" as string]: "120ms" }}
          >
            <div className="card-head">
              <h2>Review</h2>
            </div>
            <label className="field">
              <span>Reviewer</span>
              <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
            </label>
            <label className="field">
              <span>Notes</span>
              <textarea
                rows={2}
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="Optional"
              />
            </label>
            <label className="field">
              <span>Corrected score</span>
              <input
                type="number"
                min={0}
                max={100}
                step={0.1}
                value={corrected}
                onChange={(e) => setCorrected(e.target.value)}
              />
            </label>
            <div className="review-actions">
              <button type="button" className="run" disabled={busy} onClick={() => submit("confirm")}>
                Confirm
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={busy}
                onClick={() => submit("reject")}
              >
                Reject
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={busy}
                onClick={() => submit("correct")}
              >
                Correct
              </button>
            </div>
            {err ? <p className="error">{err}</p> : null}
          </section>
        ) : r.review ? (
          <section
            className="card reveal"
            style={{ ["--reveal-delay" as string]: "120ms" }}
          >
            <div className="card-head">
              <h2>Review decision</h2>
            </div>
            <p>
              <strong className="review-decision-label">
                {(r.review.decision || "—").replace(/_/g, " ")}
              </strong>{" "}
              by {r.review.reviewer || "—"}
            </p>
            {r.review.reason ? <p className="muted">{r.review.reason}</p> : null}
            <p className="muted review-when">{formatWhen(r.review.at)}</p>
          </section>
        ) : null}

        <section
          className="card reveal"
          style={{ ["--reveal-delay" as string]: "160ms" }}
        >
          <div className="card-head">
            <h2>Dialogue</h2>
          </div>
          {result.dialogue ? (
            <DialogueText text={result.dialogue} />
          ) : (
            <p className="empty">None</p>
          )}
        </section>

        <CloudPayloadsCard jobId={jobId} />
      </div>
    </div>
  );
}

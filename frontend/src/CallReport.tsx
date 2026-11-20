import { useState, type ReactNode } from "react";
import { formatWhen, labelFor } from "./format";
import type { Comparison, JobResult, Option, Reevaluation } from "./types";

type Props = {
  result: JobResult;
  sttOptions: Option[];
  llmOptions: Option[];
  displayName: string;
  jobId: string;
  onReviewed: (job: unknown) => void;
};

function Chip({
  children,
  tone = "default",
}: {
  children: ReactNode;
  tone?: "default" | "good" | "warn" | "bad";
}) {
  return <span className={`chip chip-${tone}`}>{children}</span>;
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
    <section className="card wide-card">
      <div className="card-head">
        <h2>Sent to LLM</h2>
        <span>Exact masked requests · tokens only · unmasked locally after reply</span>
      </div>
      {!data ? (
        <button type="button" className="btn-secondary" disabled={busy} onClick={load}>
          {busy ? "Loading…" : "Show LLM requests"}
        </button>
      ) : !data.logged ? (
        <p className="empty">
          No LLM requests logged for this run (masking off, cache hit, or run predates logging).
        </p>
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

  return (
    <div className="report-stack">
      <section className="card report-hero">
        <div className="report-hero-top">
          <div>
            <p className="eyebrow">Bank Alfalah · QACE secondary re-evaluation</p>
            <h2>{displayName}</h2>
            <p className="muted">
              Call {r.call_id || "—"} · Officer {r.officer_id || "—"} ·{" "}
              {r.call_category_label || r.call_category || "—"} · {result.turn_count ?? "—"} turns
            </p>
          </div>
          <div className="score-tiles">
            <div className="score-tile">
              <span>QACC original</span>
              <Score value={r.qacc?.overall} />
              <em>/ 100</em>
            </div>
            <div className="score-tile">
              <span>AI score</span>
              <Score value={r.ai?.overall} />
              <em>/ 100</em>
            </div>
            <div className="score-tile accent">
              <span>{r.provisional === false ? "Confirmed" : "Proposed revised"}</span>
              <Score
                value={
                  r.provisional === false ? r.confirmed_score : r.proposed_revised_score
                }
              />
              <em>/ 100</em>
            </div>
          </div>
        </div>

        <div className="chip-row">
          <Chip tone={classTone(r.classification)}>
            {r.classification_label || r.classification || "—"}
          </Chip>
          <Chip>{r.criteria_version || "criteria"}</Chip>
          <Chip tone={r.provisional === false ? "good" : "warn"}>
            {r.provisional === false ? "Final" : "Provisional"}
          </Chip>
          {discs.length ? (
            <Chip tone="warn">{discs.length} parameter discrepanc{discs.length === 1 ? "y" : "ies"}</Chip>
          ) : (
            <Chip tone="good">No parameter discrepancies</Chip>
          )}
        </div>

        {r.exception_reason ? <p className="error">{r.exception_reason}</p> : null}
        {r.ai?.summary ? <p className="prose">{r.ai.summary}</p> : null}

        <div className="model-pair">
          <div>
            <span>STT</span>
            <strong>{labelFor(sttOptions, result.stt_engine)}</strong>
            <em>{result.stt_engine}</em>
          </div>
          <div>
            <span>LLM</span>
            <strong>{labelFor(llmOptions, result.llm_model)}</strong>
            <em>{result.llm_model}</em>
          </div>
        </div>
      </section>

      <div className="report-grid">
        <section className="card wide-card">
          <div className="card-head">
            <h2>Parameter comparison</h2>
            <span>QACC vs AI · evidence-linked</span>
          </div>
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
                          {c.ai_confidence != null ? ` · ${Math.round(c.ai_confidence * 100)}%` : ""}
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
        </section>

        {canReview ? (
          <section className="card">
            <div className="card-head">
              <h2>QACE review</h2>
              <span>Confirm · reject · correct</span>
            </div>
            <p className="muted">
              AI findings stay provisional until a QACE reviewer acts. Confirming accepts the
              proposed revised score; rejecting keeps the original QACC score.
            </p>
            <label className="field">
              <span>Reviewer</span>
              <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
            </label>
            <label className="field">
              <span>Reason / notes</span>
              <textarea
                rows={3}
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="Optional for confirm; recommended for reject/correct"
              />
            </label>
            <label className="field">
              <span>Corrected score (if correcting)</span>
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
                Confirm AI
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={busy}
                onClick={() => submit("reject")}
              >
                Reject (keep QACC)
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={busy}
                onClick={() => submit("correct")}
              >
                Correct score
              </button>
            </div>
            {err ? <p className="error">{err}</p> : null}
          </section>
        ) : r.review ? (
          <section className="card">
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

        <section className="card">
          <div className="card-head">
            <h2>Corrected dialogue</h2>
            <span>Evidence source · STT unchanged</span>
          </div>
          {result.dialogue ? (
            <pre className="dialogue">{result.dialogue}</pre>
          ) : (
            <p className="empty">No dialogue stored.</p>
          )}
        </section>

        <CloudPayloadsCard jobId={jobId} />
      </div>
    </div>
  );
}

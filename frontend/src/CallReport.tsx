import { useEffect, useRef, useState, type ReactNode } from "react";
import { labelFor } from "./format";
import { apiFetch, withBase } from "./publicPath";
import type {
  AiHighlightItem,
  CallInsights,
  Comparison,
  JobResult,
  Option,
  Reevaluation,
} from "./types";

/** Isolate Latin / bracket tokens so they keep place inside Urdu (RTL) lines. */
const LATIN_OR_MARKER =
  /(\[[^\]]*\]|[A-Za-z][A-Za-z0-9._%+\-/@:]*(?:\s+[A-Za-z][A-Za-z0-9._%+\-/@:]*)*)/g;

const TURN_AT = /\[(\d+):(\d+(?:\.\d+)?)/;

function clockToSec(value: string): number | null {
  const match = /^(\d{1,2}):(\d{2}(?:\.\d+)?)/.exec(value.trim());
  if (!match) return null;
  return Number(match[1]) * 60 + Number(match[2]);
}

function DialogueText({
  text,
  focusSec,
  focusTick,
}: {
  text: string;
  focusSec: number | null;
  focusTick: number;
}) {
  const lines = text.split("\n");
  const lineRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const starts = lines.map((line) => {
    const match = TURN_AT.exec(line);
    return match ? Number(match[1]) * 60 + Number(match[2]) : null;
  });
  let focusIndex = -1;
  if (focusSec != null) {
    let best = Infinity;
    starts.forEach((start, index) => {
      if (start == null) return;
      const dist = Math.abs(start - focusSec);
      if (dist < best) {
        best = dist;
        focusIndex = index;
      }
    });
  }
  useEffect(() => {
    if (focusIndex >= 0) {
      lineRefs.current[focusIndex]?.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [focusIndex, focusSec, focusTick, text]);
  return (
    <pre className="dialogue">
      {lines.map((line, li) => {
        const parts = line.split(LATIN_OR_MARKER);
        const hasArabic = /[\u0600-\u06FF]/.test(line);
        const focused = li === focusIndex;
        return (
          <span
            key={li}
            ref={(node) => {
              lineRefs.current[li] = node;
            }}
            className={focused ? "dialogue-line dialogue-focus" : hasArabic ? "dialogue-line" : undefined}
          >
            {parts.map((part, i) => {
              if (!part) return null;
              if (/[A-Za-z]/.test(part) || (part.startsWith("[") && part.endsWith("]"))) {
                return (
                  <bdi key={i} className="dialogue-ltr" dir="ltr">
                    {part}
                  </bdi>
                );
              }
              if (/[\u0600-\u06FF]/.test(part)) {
                return (
                  <bdi key={i} className="dialogue-rtl" dir="rtl">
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
  notes?: string;
  onNotes: (notes: string) => void;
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

function Score({ value }: { value?: number | null }) {
  return <strong className="mono">{value == null ? "—" : value}</strong>;
}

function cruxRows(insights?: CallInsights): [string, string][] {
  if (!insights) return [];
  const named: [string, string][] = (
    [
      ["Issue", insights.issue],
      ["Asked for", insights.request],
      ["Promised", insights.commitment],
      ["Next step", insights.next_step],
    ] as [string, string | undefined][]
  ).filter((row): row is [string, string] => Boolean(row[1] && row[1].trim()));
  if (named.length) return named;
  const labels = ["Issue", "Asked for", "Promised", "Next step"];
  return (insights.key_points || [])
    .slice(0, 4)
    .map((point, index) => [labels[index] || "Point", point] as [string, string])
    .filter((row) => row[1].trim());
}

function formatClock(sec?: number | null): string {
  if (sec == null || Number.isNaN(Number(sec))) return "—";
  const n = Math.max(0, Math.round(Number(sec)));
  const m = Math.floor(n / 60);
  const s = n % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export default function CallReport({
  result,
  sttOptions,
  llmOptions,
  displayName,
  jobId,
  notes,
  onNotes,
}: Props) {
  const r: Reevaluation = result.reevaluation || {};
  const comparisons: Comparison[] = r.comparisons || [];
  const discs = r.discrepancies || comparisons.filter((c) => c.discrepancy);
  const { positive, negative } = highlightsFromComparisons(comparisons);
  const hasHighlights = positive.length > 0 || negative.length > 0;
  const leadSummary = (r.ai?.summary || "").trim();
  const [compareOpen, setCompareOpen] = useState(false);
  const [insightsOpen, setInsightsOpen] = useState(true);
  const [noteDraft, setNoteDraft] = useState(notes || "");
  const [noteMsg, setNoteMsg] = useState<string | null>(null);
  const [focus, setFocus] = useState<{ sec: number; tick: number } | null>(null);
  useEffect(() => {
    setNoteDraft(notes || "");
    setNoteMsg(null);
  }, [jobId, notes]);
  const moments = comparisons.filter((item) => {
    const outcome = (item.ai_outcome || "").toLowerCase();
    const stamp =
      item.timestamp || (item.evidence || item.explanation || "").match(/\d{1,2}:\d{2}/)?.[0];
    return Boolean(stamp) && outcome !== "compliant" && outcome !== "not_applicable";
  });
  const insights = r.insights;
  const timing = result.call_timing;
  const sentiment = (insights?.sentiment || "").toLowerCase();
  const sentimentTone =
    sentiment === "pleasant" ? "good" : sentiment === "unpleasant" ? "bad" : "default";

  const metaBits = [r.provisional === false ? "Final" : "Provisional"];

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
              {displayName.replace(/\.(mp3|wav|m4a)$/i, "")} · {result.turn_count ?? "—"} turns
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
          {timing?.duration_sec != null ? (
            <div>
              <span>Call length</span>
              <strong>{formatClock(timing.duration_sec)}</strong>
            </div>
          ) : null}
          {timing?.speech_sec != null ? (
            <div>
              <span>Talk</span>
              <strong>{formatClock(timing.speech_sec)}</strong>
            </div>
          ) : null}
          {timing?.silence_pct != null || timing?.silence_sec != null ? (
            <div>
              <span>Silence</span>
              <strong>
                {timing?.silence_sec != null ? formatClock(timing.silence_sec) : ""}
                {timing?.silence_sec != null && timing?.silence_pct != null ? " · " : ""}
                {timing?.silence_pct != null ? `${Math.round(Number(timing.silence_pct))}%` : ""}
              </strong>
            </div>
          ) : null}
          {timing?.hold_time_s != null ? (
            <div>
              <span>Hold</span>
              <strong>{formatClock(timing.hold_time_s)}</strong>
            </div>
          ) : null}
          {timing?.call_datetime ? (
            <div>
              <span>Call time</span>
              <strong>
                {Number.isNaN(Date.parse(timing.call_datetime))
                  ? timing.call_datetime
                  : new Date(timing.call_datetime).toLocaleString()}
              </strong>
            </div>
          ) : null}
        </div>
      </section>

      <div className="report-grid">
        {insights ? (
          <section
            className={`card wide-card settings-accordion reveal${insightsOpen ? " open" : ""}`}
            style={{ ["--reveal-delay" as string]: "40ms" }}
          >
            <button
              type="button"
              className="settings-accordion-trigger"
              aria-expanded={insightsOpen}
              onClick={() => setInsightsOpen((v) => !v)}
            >
              <span className="settings-accordion-titles">
                <strong>Call notes</strong>
              </span>
              <span className="settings-accordion-meta">
                {sentiment ? (
                  <Chip tone={sentimentTone}>
                    {sentiment[0].toUpperCase() + sentiment.slice(1)}
                  </Chip>
                ) : null}
                <span className="settings-accordion-toggle" aria-hidden>
                  {insightsOpen ? "Hide" : "Show"}
                </span>
              </span>
            </button>
            <div className="settings-accordion-panel" aria-hidden={!insightsOpen}>
              <div className="settings-accordion-body call-notes">
                {leadSummary ? <p className="call-notes-summary">{leadSummary}</p> : null}
                <div className="call-notes-facts">
                  {insights.call_nature ? (
                    <div>
                      <p className="call-notes-label">What the call was about</p>
                      <strong>{insights.call_nature}</strong>
                    </div>
                  ) : null}
                  {insights.product ? (
                    <div>
                      <p className="call-notes-label">Product</p>
                      <strong>
                        {insights.product.charAt(0).toUpperCase() + insights.product.slice(1)}
                      </strong>
                    </div>
                  ) : null}
                  <div>
                    <p className="call-notes-label">Satisfaction</p>
                    <strong>
                      {insights.csat && insights.csat !== "unclear"
                        ? insights.csat.charAt(0).toUpperCase() + insights.csat.slice(1)
                        : "Not clear"}
                    </strong>
                  </div>
                  <div>
                    <p className="call-notes-label">Resolved</p>
                    <strong>
                      {insights.fcr === "yes" ? "Yes" : insights.fcr === "no" ? "No" : "Not clear"}
                    </strong>
                  </div>
                </div>
                {cruxRows(insights).length ? (
                  <div className="call-notes-block">
                    <p className="call-notes-label">What happened</p>
                    <ul className="call-notes-points">
                      {cruxRows(insights).map(([label, point]) => (
                        <li key={label}>
                          <strong>{label}.</strong> {point}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                {insights.sentiment_path?.length ? (
                  <div className="call-notes-block">
                    <p className="call-notes-label">Mood through the call</p>
                    <div className="chip-row">
                      {insights.sentiment_path.map((point) => (
                        <Chip key={`${point.at}-${point.sentiment}`}>
                          {point.at} {point.sentiment}
                        </Chip>
                      ))}
                    </div>
                    {insights.mood_drop ? (
                      <p className="hint">
                        Mood dropped{insights.mood_drop_at ? ` at ${insights.mood_drop_at}` : ""}.
                      </p>
                    ) : null}
                  </div>
                ) : null}
                {insights.red_flags?.length ? (
                  <div className="call-notes-block">
                    <p className="call-notes-label">Red-flag phrases</p>
                    <div className="chip-row">
                      {insights.red_flags.map((flag) => (
                        <Chip key={flag}>{flag}</Chip>
                      ))}
                    </div>
                  </div>
                ) : null}
                {insights.keywords?.length ? (
                  <div className="call-notes-block">
                    <p className="call-notes-label">Keywords</p>
                    <div className="chip-row">
                      {insights.keywords.map((word) => (
                        <Chip key={word}>{word}</Chip>
                      ))}
                    </div>
                  </div>
                ) : null}
                {insights.coaching ? (
                  <div className="call-notes-block">
                    <p className="call-notes-label">Coaching</p>
                    <p className="call-notes-coaching">{insights.coaching}</p>
                  </div>
                ) : null}
                <div className="call-notes-facts">
                  <div>
                    <p className="call-notes-label">Script</p>
                    <strong>
                      {insights.script_adherence
                        ? insights.script_adherence === "not_set"
                          ? "No script saved"
                          : insights.script_adherence.charAt(0).toUpperCase() +
                            insights.script_adherence.slice(1)
                        : "Not checked on this call"}
                    </strong>
                  </div>
                </div>
                {insights.script_note ? <p className="muted">{insights.script_note}</p> : null}
                {insights.script_steps?.length ? (
                  <ul className="call-notes-points">
                    {insights.script_steps.map((step) => (
                      <li key={step.text}>
                        <strong>{step.said ? (step.in_order ? "Said" : "Out of order") : "Not found"}.</strong>{" "}
                        {step.text}
                      </li>
                    ))}
                  </ul>
                ) : null}
                {moments.length ? (
                  <div className="call-notes-block">
                    <p className="call-notes-label">Moments to review</p>
                    <ul className="call-notes-points">
                      {moments.map((item) => {
                        const stamp =
                          item.timestamp ||
                          (item.evidence || item.explanation || "").match(/\d{1,2}:\d{2}/)?.[0] ||
                          "";
                        const sec = stamp ? clockToSec(stamp) : null;
                        return (
                          <li key={`${item.id}-${stamp}`}>
                            {sec != null ? (
                              <button
                                type="button"
                                className="linkish"
                                onClick={() => setFocus({ sec, tick: Date.now() })}
                              >
                                {stamp}
                              </button>
                            ) : (
                              <strong>{stamp || "—"}</strong>
                            )}{" "}
                            {item.name}
                            {item.explanation ? ` — ${item.explanation}` : ""}
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                ) : null}
                <div className="call-notes-block">
                  <p className="call-notes-label">Notes</p>
                  <textarea
                    className="call-notes-input"
                    rows={3}
                    value={noteDraft}
                    placeholder="Context for this call, such as a difficult customer or a system delay"
                    onChange={(e) => setNoteDraft(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={async () => {
                      setNoteMsg(null);
                      const res = await apiFetch(`/api/runs/${jobId}/notes`, {
                        method: "PUT",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ text: noteDraft }),
                      });
                      if (!res.ok) {
                        setNoteMsg("Could not save the note");
                        return;
                      }
                      onNotes(noteDraft.trim());
                      setNoteMsg("Note saved");
                    }}
                  >
                    Save note
                  </button>
                  {noteMsg ? <p className="hint">{noteMsg}</p> : null}
                </div>
              </div>
            </div>
          </section>
        ) : null}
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
                        <th>Score</th>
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
                            {c.ai_score ?? "—"}
                            <div className="muted-cell">
                              {c.ai_outcome || ""}
                              {c.ai_confidence != null
                                ? ` · ${Math.round(c.ai_confidence * 100)}%`
                                : ""}
                            </div>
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

        <section
          className="card wide-card reveal"
          style={{ ["--reveal-delay" as string]: "160ms" }}
        >
          <div className="card-head">
            <h2>Dialogue</h2>
          </div>
          {jobId ? (
            <audio
              className="call-audio"
              controls
              preload="none"
              src={withBase(`/api/runs/${encodeURIComponent(jobId)}/audio`)}
            />
          ) : null}
          {result.dialogue ? (
            <DialogueText
              text={result.dialogue}
              focusSec={focus?.sec ?? null}
              focusTick={focus?.tick ?? 0}
            />
          ) : (
            <p className="empty">None</p>
          )}
        </section>
      </div>
    </div>
  );
}

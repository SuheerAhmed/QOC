import { useEffect, useMemo, useRef, useState } from "react";
import ConfirmDialog from "./ConfirmDialog";
import { apiFetch } from "./publicPath";
import type { CriteriaParam, CriteriaTemplate, Option } from "./types";

/** Demo lock — only these pipeline models are selectable. */
export const LOCKED_STT_ID = "whisper";
export const LOCKED_LLM_ID = "qwen3.8:27b-iq4xs";

type ReviewResult = {
  status: "clear" | "needs_work" | "uncertain" | string;
  ok_to_save?: boolean;
  issues?: string[];
  questions?: string[];
  suggested_rule?: string;
  source?: string;
};

type Props = {
  sttOptions: Option[];
  llmOptions: Option[];
  stt: string;
  llm: string;
  forceStt: boolean;
  templates: CriteriaTemplate[];
  onStt: (id: string) => void;
  onLlm: (id: string) => void;
  onForceStt: (v: boolean) => void;
  onCriteriaChanged: () => void | Promise<void>;
};

function LockIcon() {
  return (
    <svg
      className="model-option-lock-icon"
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden
    >
      <path
        d="M7 11V8a5 5 0 0 1 10 0v3M6 11h12v10H6V11Z"
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

type Draft = {
  name: string;
  rule: string;
  max_points: string;
  allow_na: boolean;
};

const emptyDraft = (): Draft => ({
  name: "",
  rule: "",
  max_points: "10",
  allow_na: false,
});

function draftFromParam(p: CriteriaParam): Draft {
  return {
    name: p.name,
    rule: p.rule,
    max_points: String(p.max_points),
    allow_na: !!p.allow_na,
  };
}

export default function Settings({
  sttOptions,
  llmOptions,
  stt,
  llm,
  forceStt,
  templates,
  onStt,
  onLlm,
  onForceStt,
  onCriteriaChanged,
}: Props) {
  const sttMeta = sttOptions.find((o) => o.id === stt);
  const llmMeta = llmOptions.find((o) => o.id === llm);

  const categories = useMemo(() => {
    const source = templates.length
      ? templates
      : [{ category: "inbound", label: "Scorecard", version: "", parameters: [] }];
    const inbound = source.find((t) => t.category === "inbound") || source[0];
    return [{ ...inbound, label: "Scorecard" }];
  }, [templates]);

  const [cat, setCat] = useState(categories[0]?.category || "inbound");
  const active = categories.find((t) => t.category === cat) || categories[0];
  const [editingId, setEditingId] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [draft, setDraft] = useState<Draft>(emptyDraft());
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [review, setReview] = useState<ReviewResult | null>(null);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<CriteriaParam | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const formRef = useRef<HTMLDivElement | null>(null);
  type PanelKey = "stt" | "llm" | "cache" | "script" | "criteria";
  const [openPanels, setOpenPanels] = useState<Record<PanelKey, boolean>>({
    stt: false,
    llm: false,
    cache: false,
    script: false,
    criteria: false,
  });
  const [scriptText, setScriptText] = useState("");
  const [scriptMsg, setScriptMsg] = useState<string | null>(null);

  useEffect(() => {
    apiFetch("/api/script")
      .then((res) => res.json())
      .then((data) => setScriptText(String(data.text || "")))
      .catch(() => setScriptText(""));
  }, []);

  useEffect(() => {
    if (!categories.some((t) => t.category === cat) && categories[0]) {
      setCat(categories[0].category);
    }
  }, [categories, cat]);

  useEffect(() => {
    if (!(adding || editingId)) return;
    // Keep the inline form in view — it opens under the row, not at page bottom.
    const t = window.setTimeout(() => {
      formRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 50);
    return () => window.clearTimeout(t);
  }, [adding, editingId]);

  function startAdd() {
    setAdding(true);
    setEditingId(null);
    setDraft(emptyDraft());
    setErr(null);
    setMsg(null);
    setReview(null);
  }

  function startEdit(p: CriteriaParam) {
    setAdding(false);
    setEditingId(p.id);
    setDraft(draftFromParam(p));
    setErr(null);
    setMsg(null);
    setReview(null);
  }

  function cancelForm() {
    setAdding(false);
    setEditingId(null);
    setDraft(emptyDraft());
    setErr(null);
    setReview(null);
  }

  function renderParamForm(title: string) {
    return (
      <div className="criteria-form" ref={formRef}>
        <h3>{title}</h3>
        <label className="field">
          <span>Name</span>
          <input
            value={draft.name}
            onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
            placeholder="Parameter name"
          />
        </label>
        <label className="field">
          <span>Max points</span>
          <input
            type="text"
            inputMode="decimal"
            value={draft.max_points}
            onChange={(e) => setDraft((d) => ({ ...d, max_points: e.target.value }))}
          />
        </label>
        <label className="field">
          <span>Rule</span>
          <textarea
            rows={3}
            value={draft.rule}
            onChange={(e) => setDraft((d) => ({ ...d, rule: e.target.value }))}
            placeholder="Pass / partial / fail criteria"
          />
        </label>
        <label className="settings-toggle compact-toggle">
          <input
            type="checkbox"
            checked={draft.allow_na}
            onChange={(e) => setDraft((d) => ({ ...d, allow_na: e.target.checked }))}
          />
          <span>
            <strong>Allow N/A</strong>
          </span>
        </label>

        <div className="criteria-form-actions">
          <button
            type="button"
            className="btn-secondary"
            disabled={reviewBusy || busy}
            onClick={reviewRule}
          >
            {reviewBusy ? "Reviewing…" : "AI review"}
          </button>
          <div className="criteria-form-right">
            <button type="button" className="btn-secondary" disabled={busy} onClick={cancelForm}>
              Cancel
            </button>
            <button type="button" className="run criteria-save" disabled={busy} onClick={saveParam}>
              {busy ? "Saving…" : "Save"}
            </button>
          </div>
        </div>

        {review ? (
          <div className={`criteria-review status-${review.status}`}>
            <strong>
              AI review: {review.status}
              {review.source ? ` · ${review.source}` : ""}
            </strong>
            {(review.issues || []).length ? (
              <ul>
                {review.issues!.map((x) => (
                  <li key={x}>{x}</li>
                ))}
              </ul>
            ) : null}
            {(review.questions || []).length ? (
              <>
                <p className="muted">Questions</p>
                <ul>
                  {review.questions!.map((x) => (
                    <li key={x}>{x}</li>
                  ))}
                </ul>
              </>
            ) : null}
            {review.suggested_rule ? (
              <div className="criteria-suggest">
                <p className="muted">Suggested rule</p>
                <p>{review.suggested_rule}</p>
                <button
                  type="button"
                  className="linkish"
                  onClick={() =>
                    setDraft((d) => ({
                      ...d,
                      rule: review.suggested_rule || d.rule,
                    }))
                  }
                >
                  Use suggested rule
                </button>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    );
  }

  async function saveParam() {
    setBusy(true);
    setErr(null);
    setMsg(null);
    const pts = Number(draft.max_points);
    if (Number.isNaN(pts)) {
      setErr("Max points must be a number");
      setBusy(false);
      return;
    }
    try {
      const body = {
        name: draft.name.trim(),
        rule: draft.rule.trim(),
        max_points: pts,
        allow_na: draft.allow_na,
      };
      const url =
        adding || !editingId
          ? `/api/criteria/${encodeURIComponent(cat)}/parameters`
          : `/api/criteria/${encodeURIComponent(cat)}/parameters/${encodeURIComponent(editingId)}`;
      const res = await apiFetch(url, {
        method: adding || !editingId ? "POST" : "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(
          typeof data.detail === "string" ? data.detail : "Save failed"
        );
      }
      setMsg(adding ? "Parameter added" : "Parameter updated");
      cancelForm();
      await onCriteriaChanged();
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Save failed");
    } finally {
      setBusy(false);
    }
  }

  function requestDeleteParam(p: CriteriaParam) {
    setErr(null);
    setPendingDelete(p);
  }

  async function confirmDeleteParam() {
    const p = pendingDelete;
    if (!p) return;
    setDeleteBusy(true);
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await apiFetch(
        `/api/criteria/${encodeURIComponent(cat)}/parameters/${encodeURIComponent(p.id)}`,
        { method: "DELETE" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(
          typeof data.detail === "string" ? data.detail : "Delete failed"
        );
      }
      setMsg(`Deleted “${p.name}”`);
      if (editingId === p.id) cancelForm();
      setPendingDelete(null);
      await onCriteriaChanged();
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Delete failed");
      setPendingDelete(null);
    } finally {
      setDeleteBusy(false);
      setBusy(false);
    }
  }

  async function reviewRule() {
    setReviewBusy(true);
    setReview(null);
    setErr(null);
    try {
      const pts = Number(draft.max_points);
      const res = await apiFetch("/api/criteria/review-rule", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: draft.name.trim(),
          rule: draft.rule.trim(),
          max_points: Number.isNaN(pts) ? 10 : pts,
          allow_na: draft.allow_na,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(
          typeof data.detail === "string" ? data.detail : "Review failed"
        );
      }
      setReview(data as ReviewResult);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Review failed");
    } finally {
      setReviewBusy(false);
    }
  }

  const showForm = adding || !!editingId;

  function togglePanel(key: PanelKey) {
    setOpenPanels((prev) => ({ ...prev, [key]: !prev[key] }));
  }

  function panelHeader(
    key: PanelKey,
    title: string,
    meta: string,
    summary?: string | null
  ) {
    const open = openPanels[key];
    return (
      <button
        type="button"
        className="settings-accordion-trigger"
        aria-expanded={open}
        onClick={() => togglePanel(key)}
      >
        <span className="settings-accordion-titles">
          <strong>{title}</strong>
          {summary ? <em>{summary}</em> : null}
        </span>
        <span className="settings-accordion-meta">
          <span className="settings-accordion-pill">{meta}</span>
          <span className="settings-accordion-toggle" aria-hidden>
            {open ? "Hide" : "Show"}
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden>
              <path
                d={open ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"}
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
        </span>
      </button>
    );
  }

  return (
    <div className="settings-page">
      <p className="muted settings-lead reveal" style={{ ["--reveal-delay" as string]: "0ms" }}>
        Speech to text and the scoring model stay locked. The scorecard and script can be
        changed here. People, agents, campaigns, and teams are on Directory.
      </p>
      <div className="settings-stack reveal" style={{ ["--reveal-delay" as string]: "40ms" }}>
        <p className="settings-stack-label">Models</p>

        <section className={`card settings-accordion${openPanels.stt ? " open" : ""}`}>
          {panelHeader(
            "stt",
            "Speech to text",
            "Local",
            sttMeta ? sttMeta.label : null
          )}
          <div className="settings-accordion-panel" aria-hidden={!openPanels.stt}>
            <div className="settings-accordion-body">
              <div className="model-option-list" role="radiogroup" aria-label="STT model">
                {sttOptions.map((o) => {
                  const locked = o.id !== LOCKED_STT_ID;
                  const active = stt === o.id;
                  return (
                    <button
                      key={o.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      aria-disabled={locked}
                      disabled={locked}
                      title={locked ? "Locked for this deploy" : undefined}
                      className={
                        active
                          ? "model-option active"
                          : locked
                            ? "model-option locked"
                            : "model-option"
                      }
                      onClick={() => {
                        if (!locked) onStt(o.id);
                      }}
                    >
                      <span className="model-option-radio" aria-hidden />
                      <span className="model-option-body">
                        <strong>{o.label}</strong>
                        {o.detail ? <em>{o.detail}</em> : null}
                      </span>
                      {locked ? (
                        <span className="model-option-lock" aria-label="Locked">
                          <LockIcon />
                        </span>
                      ) : null}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        <section className={`card settings-accordion${openPanels.llm ? " open" : ""}`}>
          {panelHeader(
            "llm",
            "LLM",
            "Scoring",
            llmMeta
              ? `${llmMeta.label}${llmMeta.backend ? ` · ${llmMeta.backend}` : ""}`
              : null
          )}
          <div className="settings-accordion-panel" aria-hidden={!openPanels.llm}>
            <div className="settings-accordion-body">
              <div className="model-option-list" role="radiogroup" aria-label="LLM model">
                {llmOptions.map((o) => {
                  const locked = o.id !== LOCKED_LLM_ID;
                  const active = llm === o.id;
                  return (
                    <button
                      key={o.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      aria-disabled={locked}
                      disabled={locked}
                      title={locked ? "Locked for this deploy" : undefined}
                      className={
                        active
                          ? "model-option active"
                          : locked
                            ? "model-option locked"
                            : "model-option"
                      }
                      onClick={() => {
                        if (!locked) onLlm(o.id);
                      }}
                    >
                      <span className="model-option-radio" aria-hidden />
                      <span className="model-option-body">
                        <strong>{o.label}</strong>
                        <em>
                          {o.backend === "ollama"
                            ? "Local · PII not masked"
                            : o.backend === "openai"
                              ? "Cloud · PII masked"
                              : o.backend === "openrouter"
                                ? "OpenRouter · PII masked"
                                : o.backend || o.detail || o.id}
                        </em>
                      </span>
                      {locked ? (
                        <span className="model-option-lock" aria-label="Locked">
                          <LockIcon />
                        </span>
                      ) : null}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        <section className={`card settings-accordion${openPanels.cache ? " open" : ""}`}>
          {panelHeader(
            "cache",
            "Caching",
            "Re-runs",
            forceStt ? "Force fresh" : "Cache on"
          )}
          <div className="settings-accordion-panel" aria-hidden={!openPanels.cache}>
            <div className="settings-accordion-body">
              <label className="settings-toggle">
                <input
                  type="checkbox"
                  checked={forceStt}
                  onChange={(e) => onForceStt(e.target.checked)}
                />
                <span>
                  <strong>Force fresh run</strong>
                  <em>Ignore STT / LLM / score caches</em>
                </span>
              </label>
            </div>
          </div>
        </section>

        <section className={`card settings-accordion${openPanels.script ? " open" : ""}`}>
          {panelHeader("script", "Approved script", "Checked in order", scriptText.trim() ? "Set" : "Empty")}
          <div className="settings-accordion-panel" aria-hidden={!openPanels.script}>
            <div className="settings-accordion-body">
              <p className="muted">
                One line is one step. The report checks that those lines were said in this order.
                A call does not need to be scored again after you save the script.
              </p>
              <textarea
                className="call-notes-input"
                rows={6}
                value={scriptText}
                onChange={(e) => setScriptText(e.target.value)}
              />
              <button
                type="button"
                className="run"
                onClick={async () => {
                  setScriptMsg(null);
                  const res = await apiFetch("/api/script", {
                    method: "PUT",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ text: scriptText }),
                  });
                  setScriptMsg(res.ok ? "Script saved" : "Could not save the script");
                }}
              >
                Save script
              </button>
              {scriptMsg ? <p className="settings-ok">{scriptMsg}</p> : null}
            </div>
          </div>
        </section>

      </div>

      <div
        className="settings-stack reveal"
        style={{ ["--reveal-delay" as string]: "60ms" }}
      >
        <p className="settings-stack-label">Scoring</p>

        <section
          className={`card settings-accordion criteria-card${openPanels.criteria ? " open" : ""}`}
        >
          {panelHeader(
            "criteria",
            "Score parameters",
            "One scorecard",
            `${categories.reduce((n, t) => n + t.parameters.length, 0)} params`
          )}
          <div className="settings-accordion-panel" aria-hidden={!openPanels.criteria}>
            <div className="settings-accordion-body">
              <div className="criteria-toolbar">
                <p className="muted">
                  {active?.parameters.length || 0} · max{" "}
                  {(active?.parameters || []).reduce(
                    (s, p) => s + Number(p.max_points || 0),
                    0
                  )}
                </p>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={busy || showForm}
                  onClick={startAdd}
                >
                  Add
                </button>
              </div>

              {err ? <p className="error">{err}</p> : null}
              {msg ? <p className="settings-ok">{msg}</p> : null}

              {adding ? renderParamForm("New parameter") : null}

              <ul className="criteria-list">
                {(active?.parameters || []).map((p) => (
                  <li
                    key={p.id}
                    className={
                      editingId === p.id ? "criteria-item editing" : "criteria-item"
                    }
                  >
                    <div className="criteria-item-row">
                      <div className="criteria-item-main">
                        <strong>{p.name}</strong>
                        <span className="mono">max {p.max_points}</span>
                        {p.allow_na ? <span className="criteria-pill">N/A ok</span> : null}
                        {editingId === p.id ? null : <p>{p.rule}</p>}
                      </div>
                      <div className="criteria-item-actions">
                        <button
                          type="button"
                          className="linkish"
                          disabled={busy || (showForm && editingId !== p.id)}
                          onClick={() => startEdit(p)}
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          className="linkish danger"
                          disabled={busy || deleteBusy}
                          onClick={() => requestDeleteParam(p)}
                        >
                          Delete
                        </button>
                      </div>
                    </div>
                    {editingId === p.id ? renderParamForm("Edit parameter") : null}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      </div>
      <ConfirmDialog
        open={!!pendingDelete}
        title="Delete parameter"
        message={
          pendingDelete
            ? `Delete “${pendingDelete.name}” from ${active?.label || cat}? Past runs keep their own snapshot.`
            : ""
        }
        confirmLabel="Delete"
        busy={deleteBusy}
        onCancel={() => {
          if (!deleteBusy) setPendingDelete(null);
        }}
        onConfirm={() => void confirmDeleteParam()}
      />
    </div>
  );
}

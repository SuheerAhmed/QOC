import { useCallback, useEffect, useMemo, useState } from "react";
import "./App.css";

type Option = { id: string; label: string; detail?: string; backend?: string };

type JobResult = {
  file: string;
  source_name?: string;
  stt_engine: string;
  llm_model: string;
  bullets: string[];
  dialogue?: string;
  turn_count?: number;
};

type Job = {
  id: string;
  status: string;
  stage?: string;
  progress?: number;
  message?: string;
  source_name?: string;
  stt_engine?: string;
  llm_model?: string;
  result?: JobResult | null;
  error?: string | null;
};

type RunSummary = {
  id: string;
  source_name: string;
  file?: string;
  stt_engine?: string;
  llm_model?: string;
  turn_count?: number;
  created_at?: string;
  updated_at?: string;
  bullet_count?: number;
};

const STAGES: Record<string, string> = {
  queued: "Queued",
  stt: "Speech to text",
  llm: "Dialogue correction",
  analysis: "English summary",
  done: "Done",
  error: "Failed",
};

function labelFor(options: Option[], id: string | undefined, fallback = "—") {
  if (!id) return fallback;
  return options.find((o) => o.id === id)?.label || id;
}

function formatWhen(iso?: string) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function App() {
  const [sttOptions, setSttOptions] = useState<Option[]>([]);
  const [llmOptions, setLlmOptions] = useState<Option[]>([]);
  const [stt, setStt] = useState("whisper");
  const [llm, setLlm] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<Job | null>(null);
  const [runsError, setRunsError] = useState<string | null>(null);

  const refreshRuns = useCallback(async () => {
    try {
      const res = await fetch("/api/runs");
      if (!res.ok) throw new Error("Failed to load runs");
      const data = await res.json();
      setRuns(data.runs || []);
      setRunsError(null);
    } catch {
      setRunsError("Could not load previous runs.");
    }
  }, []);

  useEffect(() => {
    fetch("/api/options")
      .then((r) => r.json())
      .then((data) => {
        setSttOptions(data.stt || []);
        setLlmOptions(data.llm || []);
        setStt(data.defaults?.stt || "whisper");
        setLlm(data.defaults?.llm || data.llm?.[0]?.id || "");
      })
      .catch(() => setError("Could not reach API. Start uvicorn on port 8000."));
    refreshRuns();
  }, [refreshRuns]);

  useEffect(() => {
    if (!job?.id || job.status === "done" || job.status === "error") return;
    const t = window.setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${job.id}`);
        if (!res.ok) return;
        const next: Job = await res.json();
        setJob(next);
        if (next.status === "done" || next.status === "error") {
          setBusy(false);
          if (next.status === "error") setError(next.message || "Analysis failed");
          if (next.status === "done") {
            setSelectedRunId(next.id);
            setSelectedRun(next);
            refreshRuns();
          }
        }
      } catch {
        /* keep polling */
      }
    }, 1500);
    return () => window.clearInterval(t);
  }, [job?.id, job?.status, refreshRuns]);

  useEffect(() => {
    if (!selectedRunId) {
      setSelectedRun(null);
      return;
    }
    if (selectedRun?.id === selectedRunId && selectedRun.result) return;
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(`/api/runs/${selectedRunId}`);
        if (!res.ok) throw new Error("Run not found");
        const data: Job = await res.json();
        if (!cancelled) setSelectedRun(data);
      } catch {
        if (!cancelled) setSelectedRun(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedRunId, selectedRun?.id, selectedRun?.result]);

  const canRun = useMemo(() => !!file && !!stt && !!llm && !busy, [file, stt, llm, busy]);

  async function onAnalyze() {
    if (!file || !canRun) return;
    setError(null);
    setBusy(true);
    setJob(null);
    setSelectedRunId(null);
    setSelectedRun(null);
    const body = new FormData();
    body.append("file", file);
    body.append("stt_engine", stt);
    body.append("llm_model", llm);
    try {
      const res = await fetch("/api/analyze", { method: "POST", body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setJob({ id: data.job_id, status: "queued", message: "Queued", progress: 0 });
    } catch (e) {
      setBusy(false);
      setError(e instanceof Error ? e.message : "Request failed");
    }
  }

  const viewing = selectedRun?.status === "done" ? selectedRun : job?.status === "done" ? job : null;
  const bullets = viewing?.result?.bullets || [];
  const stageLabel = STAGES[job?.stage || job?.status || ""] || job?.message || "";
  const displayName =
    viewing?.result?.source_name ||
    viewing?.source_name ||
    viewing?.result?.file ||
    "—";

  return (
    <div className="page">
      <header className="hero">
        <p className="brand">QOC</p>
        <h1>Call analysis</h1>
        <p className="lede">
          Upload a stereo call, pick STT and LLM, then get a clean English summary of what was discussed.
        </p>
      </header>

      <section className="panel">
        <label className="field">
          <span>Audio</span>
          <input
            type="file"
            accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.webm"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
          {file ? <em className="hint">{file.name}</em> : <em className="hint">MP3, WAV, or similar</em>}
        </label>

        <div className="row">
          <label className="field">
            <span>STT model</span>
            <select value={stt} onChange={(e) => setStt(e.target.value)}>
              {sttOptions.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>
            <em className="hint">{sttOptions.find((o) => o.id === stt)?.detail}</em>
          </label>

          <label className="field">
            <span>LLM</span>
            <select value={llm} onChange={(e) => setLlm(e.target.value)}>
              {llmOptions.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>
            <em className="hint">{llmOptions.find((o) => o.id === llm)?.backend}</em>
          </label>
        </div>

        <button className="run" type="button" disabled={!canRun} onClick={onAnalyze}>
          {busy ? "Working…" : "Analyze call"}
        </button>

        {busy || (job && job.status !== "done" && job.status !== "error") ? (
          <div className="progress" aria-live="polite">
            <div className="bar">
              <i style={{ width: `${Math.round((job?.progress || 0.05) * 100)}%` }} />
            </div>
            <p>{stageLabel || "Starting…"}</p>
          </div>
        ) : null}

        {error ? <p className="error">{error}</p> : null}
      </section>

      <section className="panel history">
        <div className="result-head">
          <h2>Previous runs</h2>
          <p>Open a file to see which STT and LLM produced that result.</p>
        </div>

        {runsError ? <p className="error">{runsError}</p> : null}

        {runs.length === 0 && !runsError ? (
          <p className="empty">No completed runs yet. Analyze a call to start comparing.</p>
        ) : (
          <ul className="run-list">
            {runs.map((r) => {
              const active = r.id === selectedRunId;
              return (
                <li key={r.id}>
                  <button
                    type="button"
                    className={active ? "run-item active" : "run-item"}
                    onClick={() => setSelectedRunId(r.id)}
                  >
                    <span className="run-name">{r.source_name}</span>
                    <span className="run-meta">
                      {labelFor(sttOptions, r.stt_engine)} · {labelFor(llmOptions, r.llm_model)}
                      {r.updated_at || r.created_at ? ` · ${formatWhen(r.updated_at || r.created_at)}` : ""}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {viewing?.result && bullets.length > 0 ? (
        <section className="panel result">
          <div className="result-head">
            <h2>What was discussed</h2>
            <p>{displayName}</p>
          </div>

          <div className="model-pair" aria-label="Models used">
            <div>
              <span>STT</span>
              <strong>{labelFor(sttOptions, viewing.result.stt_engine)}</strong>
              <em>{viewing.result.stt_engine}</em>
            </div>
            <div>
              <span>LLM</span>
              <strong>{labelFor(llmOptions, viewing.result.llm_model)}</strong>
              <em>{viewing.result.llm_model}</em>
            </div>
          </div>

          <p className="result-sub">
            {viewing.result.turn_count ?? "—"} turns · {bullets.length} bullets
          </p>

          <ul>
            {bullets.map((b, i) => (
              <li key={`${i}-${b.slice(0, 24)}`}>{b}</li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import CallReport from "./CallReport";
import ConfirmDialog from "./ConfirmDialog";
import Dashboard from "./Dashboard";
import IconButton, { TrashIcon } from "./IconButton";
import Layout, { type Tab } from "./Layout";
import Settings, { LOCKED_LLM_ID, LOCKED_STT_ID } from "./Settings";
import {
  validateBatchDefaults,
  validateBatchManifest,
} from "./manifestValidate";
import type {
  Batch,
  CriteriaTemplate,
  Dashboard as Dash,
  Job,
  Option,
  RunSummary,
} from "./types";

const STAGES: Record<string, string> = {
  queued: "Queued",
  stt: "Speech to text",
  llm: "Dialogue correction",
  reevaluation: "QACE parameter scoring",
  done: "Done",
  error: "Failed",
  cancelled: "Cancelled",
};

type SessionsTab = "completed" | "queue";

type DeleteConfirm =
  | { mode: "one"; id: string; name: string; fromQueue?: boolean }
  | { mode: "bulk"; ids: string[]; fromQueue: boolean };

const LS_STT = "qace.stt";
const LS_LLM = "qace.llm";
/** v2: default cache-on for demo speed (old key may have Force fresh stuck on). */
const LS_FORCE = "qace.forceStt.v2";

const SESSIONS_DEFAULT_PAGE_SIZE = 8;
const SESSIONS_MIN_PAGE_SIZE = 1;
const SESSIONS_MAX_PAGE_SIZE = 500;

function emptyScores(tmpl: CriteriaTemplate | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!tmpl) return out;
  for (const p of tmpl.parameters) out[p.id] = "";
  return out;
}

function fullCreditScores(tmpl: CriteriaTemplate | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!tmpl) return out;
  for (const p of tmpl.parameters) {
    out[p.id] = p.allow_na ? "" : String(p.max_points);
  }
  return out;
}

/** Accept only empty or a number in [0, max]. Reject over-max keystrokes. */
function acceptScore(raw: string, max: number): string | null {
  if (raw === "") return "";
  if (!/^\d*\.?\d*$/.test(raw)) return null;
  if (raw === "." || raw.endsWith(".")) return raw;
  const n = Number(raw);
  if (Number.isNaN(n) || n < 0 || n > max) return null;
  return raw;
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function useMobileLayout(maxWidth = 860) {
  const [mobile, setMobile] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia(`(max-width: ${maxWidth}px)`).matches : false
  );
  useEffect(() => {
    const mq = window.matchMedia(`(max-width: ${maxWidth}px)`);
    const onChange = () => setMobile(mq.matches);
    onChange();
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [maxWidth]);
  return mobile;
}

export default function App() {
  const isMobile = useMobileLayout(860);
  const [tab, setTab] = useState<Tab>("dashboard");
  const [apiOk, setApiOk] = useState<boolean | null>(null);
  const [sttOptions, setSttOptions] = useState<Option[]>([]);
  const [llmOptions, setLlmOptions] = useState<Option[]>([]);
  const [templates, setTemplates] = useState<CriteriaTemplate[]>([]);
  const [stt, setStt] = useState(LOCKED_STT_ID);
  const [llm, setLlm] = useState(LOCKED_LLM_ID);
  const [intakeMode, setIntakeMode] = useState<"single" | "batch">("single");
  const [intakeOpen, setIntakeOpen] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [sessionsOpen, setSessionsOpen] = useState(false);
  const [selectedSessionIds, setSelectedSessionIds] = useState<string[]>([]);
  const [bulkBusy, setBulkBusy] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState<DeleteConfirm | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [manifestText, setManifestText] = useState("");
  const [manifestName, setManifestName] = useState<string | null>(null);
  const [manifestErrors, setManifestErrors] = useState<string[]>([]);
  const [batch, setBatch] = useState<Batch | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const batchInputRef = useRef<HTMLInputElement>(null);
  const manifestInputRef = useRef<HTMLInputElement>(null);
  const accordionRef = useRef<HTMLDivElement>(null);
  const [callId, setCallId] = useState("");
  const [officerId, setOfficerId] = useState("");
  const [officerName, setOfficerName] = useState("");
  const [callCategory, setCallCategory] = useState("inbound");
  const [qaccOverall, setQaccOverall] = useState("");
  const [paramScores, setParamScores] = useState<Record<string, string>>({});
  const [scoreHint, setScoreHint] = useState<string | null>(null);
  const [forceStt, setForceStt] = useState(
    () => localStorage.getItem(LS_FORCE) === "true"
  );
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [queueItems, setQueueItems] = useState<RunSummary[]>([]);
  const [sessionsTab, setSessionsTab] = useState<SessionsTab>("completed");
  const [sessionsPage, setSessionsPage] = useState(1);
  const [sessionsPageDraft, setSessionsPageDraft] = useState("1");
  const [sessionsPageSize, setSessionsPageSize] = useState(SESSIONS_DEFAULT_PAGE_SIZE);
  const [sessionsPageSizeDraft, setSessionsPageSizeDraft] = useState(
    String(SESSIONS_DEFAULT_PAGE_SIZE)
  );
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<Job | null>(null);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [dash, setDash] = useState<Dash | null>(null);
  const [dashError, setDashError] = useState<string | null>(null);

  const activeTemplate = useMemo(
    () => templates.find((t) => t.category === callCategory),
    [templates, callCategory]
  );

  useEffect(() => {
    localStorage.setItem(LS_STT, stt);
  }, [stt]);
  useEffect(() => {
    if (llm) localStorage.setItem(LS_LLM, llm);
  }, [llm]);
  useEffect(() => {
    localStorage.setItem(LS_FORCE, forceStt ? "true" : "false");
  }, [forceStt]);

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

  const refreshQueue = useCallback(async () => {
    try {
      const res = await fetch("/api/queue");
      if (!res.ok) throw new Error("Failed to load queue");
      const data = await res.json();
      const items: RunSummary[] = data.items || [];
      setQueueItems(items);
      return items;
    } catch {
      return null;
    }
  }, []);

  const refreshDash = useCallback(async () => {
    try {
      const res = await fetch("/api/dashboard");
      if (!res.ok) throw new Error("Failed");
      setDash(await res.json());
      setDashError(null);
    } catch {
      setDashError("Could not load dashboard.");
    }
  }, []);

  const refreshOptions = useCallback(async (opts?: { initDefaults?: boolean }) => {
    const initDefaults = !!opts?.initDefaults;
    try {
      const r = await fetch("/api/options");
      const data = await r.json();
      setSttOptions(data.stt || []);
      setLlmOptions(data.llm || []);
      setTemplates(data.criteria_templates || []);
      setApiOk(true);
      if (!initDefaults) return;
      // Demo lock: Whisper large-v3 + local Qwen3.8 27B only.
      setStt(LOCKED_STT_ID);
      setLlm(LOCKED_LLM_ID);
      const cat = data.defaults?.call_category || "inbound";
      setCallCategory(cat);
      const tmpl = (data.criteria_templates || []).find(
        (t: CriteriaTemplate) => t.category === cat
      );
      setParamScores(emptyScores(tmpl));
    } catch {
      setApiOk(false);
      if (initDefaults) {
        setError("Could not reach API. Start uvicorn on port 8000.");
      }
    }
  }, []);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => setApiOk(r.ok))
      .catch(() => setApiOk(false));
    refreshOptions({ initDefaults: true });
    refreshRuns();
    refreshDash();
    refreshQueue().then((items) => {
      if (items && items.length > 0) {
        setSessionsTab("queue");
        const active = items.find((i) => i.status === "running") || items[0];
        if (active?.id) {
          setJob({
            id: active.id,
            status: active.status || "queued",
            stage: active.stage,
            progress: active.progress,
            message: active.message,
            source_name: active.source_name,
            call_id: active.call_id,
          });
          setBusy(true);
        }
      }
    });
  }, [refreshRuns, refreshDash, refreshQueue, refreshOptions]);

  useEffect(() => {
    setParamScores((prev) => {
      const next = emptyScores(activeTemplate);
      for (const id of Object.keys(next)) {
        if (prev[id] != null && prev[id] !== "") next[id] = prev[id];
      }
      return next;
    });
  }, [activeTemplate]);

  // Keep latest job/batch ids in refs so the poll interval never hammers a
  // deleted id from a stale closure (multi-tab delete).
  const jobRef = useRef(job);
  const batchRef = useRef(batch);
  const deadJobIdsRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    jobRef.current = job;
  }, [job]);
  useEffect(() => {
    batchRef.current = batch;
  }, [batch]);

  const adoptQueueHead = useCallback((items: RunSummary[] | null | undefined) => {
    if (!items || items.length === 0) {
      setJob(null);
      setBusy(false);
      setSessionsTab("completed");
      return;
    }
    const active = items.find((i) => i.status === "running") || items[0];
    if (!active?.id || deadJobIdsRef.current.has(active.id)) {
      setJob(null);
      setBusy(false);
      return;
    }
    setJob({
      id: active.id,
      status: active.status || "queued",
      stage: active.stage,
      progress: active.progress,
      message: active.message,
      source_name: active.source_name,
      call_id: active.call_id,
    });
    setBusy(true);
  }, []);

  // Single poll loop while work is outstanding (avoids duplicate /api/queue spam).
  useEffect(() => {
    const jobActive =
      !!job?.id &&
      job.status !== "done" &&
      job.status !== "error" &&
      job.status !== "cancelled";
    const batchActive =
      !!batch?.id && !["done", "done_with_errors", "error"].includes(batch.status);
    const queueActive = queueItems.length > 0;
    if (!jobActive && !batchActive && !queueActive) return;

    let stopped = false;

    const tick = async () => {
      if (stopped) return;
      try {
        const items = await refreshQueue();
        if (stopped) return;

        const liveBatch = batchRef.current;
        if (
          liveBatch?.id &&
          !["done", "done_with_errors", "error"].includes(liveBatch.status)
        ) {
          const bRes = await fetch(`/api/batches/${liveBatch.id}`);
          if (stopped) return;
          if (bRes.ok) {
            const nextBatch: Batch = await bRes.json();
            setBatch(nextBatch);
            if (["done", "done_with_errors", "error"].includes(nextBatch.status)) {
              setBusy(false);
              await refreshRuns();
              await refreshDash();
              setSessionsTab("completed");
              const firstDone = (nextBatch.items || []).find((i) => i.status === "done");
              if (firstDone?.job_id) setSelectedRunId(firstDone.job_id);
            }
          } else if (bRes.status === 404) {
            setBatch(null);
          }
        }

        const liveJob = jobRef.current;
        const liveJobActive =
          !!liveJob?.id &&
          liveJob.status !== "done" &&
          liveJob.status !== "error" &&
          liveJob.status !== "cancelled" &&
          !deadJobIdsRef.current.has(liveJob.id);

        // Only watch ids that are still in the live queue. Never keep polling a
        // local job id after another tab deleted it (that caused endless 404s).
        const queueWatchId =
          items?.find((i) => i.status === "running" && !deadJobIdsRef.current.has(i.id))
            ?.id ||
          items?.find((i) => !deadJobIdsRef.current.has(i.id))?.id;

        if (liveJobActive && liveJob?.id && items && !items.some((i) => i.id === liveJob.id)) {
          // Local job left the queue — finished elsewhere, or deleted in another tab.
          const res = await fetch(`/api/jobs/${liveJob.id}`);
          if (stopped) return;
          if (res.status === 404) {
            deadJobIdsRef.current.add(liveJob.id);
            setSelectedRunId((cur) => (cur === liveJob.id ? null : cur));
            setSelectedRun((cur) => (cur?.id === liveJob.id ? null : cur));
            adoptQueueHead(items);
            return;
          }
          if (res.ok) {
            const next: Job = await res.json();
            if (next.status === "done" || next.status === "error" || next.status === "cancelled") {
              setJob(next);
              await refreshRuns();
              await refreshDash();
              if (next.status === "error") setError(next.message || "Re-evaluation failed");
              if (next.status === "done") {
                setSelectedRunId(next.id);
                setSelectedRun(next);
              }
              adoptQueueHead(items);
              return;
            }
          }
          // Still exists but not queued and not terminal — drop local watch.
          setJob(null);
          adoptQueueHead(items);
          return;
        }

        const watchId = queueWatchId || (liveJobActive ? liveJob?.id : undefined);
        if (!watchId) {
          if (!items || items.length === 0) {
            setBusy(false);
            if (liveJobActive) setJob(null);
          }
          return;
        }

        const res = await fetch(`/api/jobs/${watchId}`);
        if (stopped) return;
        if (res.status === 404) {
          deadJobIdsRef.current.add(watchId);
          setSelectedRunId((cur) => (cur === watchId ? null : cur));
          setSelectedRun((cur) => (cur?.id === watchId ? null : cur));
          if (jobRef.current?.id === watchId) setJob(null);
          const still = await refreshQueue();
          if (stopped) return;
          adoptQueueHead(still);
          return;
        }
        if (!res.ok) return;
        const next: Job = await res.json();
        setJob(next);

        if (next.status === "done" || next.status === "error" || next.status === "cancelled") {
          const stillQueued = await refreshQueue();
          if (stopped) return;
          await refreshRuns();
          await refreshDash();
          if (next.status === "error") setError(next.message || "Re-evaluation failed");
          if (next.status === "done") {
            setSelectedRunId(next.id);
            setSelectedRun(next);
          }
          adoptQueueHead(stillQueued);
        }
      } catch {
        /* keep polling */
      }
    };

    void tick();
    const t = window.setInterval(tick, 3000);
    return () => {
      stopped = true;
      window.clearInterval(t);
    };
  }, [
    job?.id,
    job?.status,
    batch?.id,
    batch?.status,
    queueItems.length,
    adoptQueueHead,
    refreshRuns,
    refreshDash,
    refreshQueue,
  ]);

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

  const batchGate = useMemo(() => {
    if (intakeMode !== "batch") return { ok: true, errors: [] as string[] };
    if (!batchFiles.length) {
      return { ok: false, errors: ["Select at least one audio file"] };
    }
    if (manifestText.trim()) {
      return validateBatchManifest(manifestText, batchFiles, templates);
    }
    return validateBatchDefaults(
      officerId,
      officerName,
      callCategory,
      qaccOverall,
      paramScores,
      templates
    );
  }, [
    intakeMode,
    batchFiles,
    manifestText,
    officerId,
    officerName,
    callCategory,
    qaccOverall,
    paramScores,
    templates,
  ]);

  const canRun = useMemo(() => {
    if (!stt || !llm) return false;
    if (intakeMode === "batch") return batchGate.ok;
    return !!file;
  }, [intakeMode, file, batchGate.ok, stt, llm]);

  const queueBusy = queueItems.length > 0 || busy;

  const pickFile = useCallback((f: File | null | undefined) => {
    if (!f) {
      setFile(null);
      return;
    }
    setFile(f);
    setDetailsOpen(true);
    if (!callId.trim()) setCallId(f.name.replace(/\.[^.]+$/, ""));
  }, [callId]);

  const pickBatchFiles = useCallback((list: FileList | File[] | null | undefined) => {
    if (!list) {
      setBatchFiles([]);
      return;
    }
    const next = Array.from(list).filter((f) => !/\.(csv|json|txt)$/i.test(f.name));
    setBatchFiles(next);
    if (next.length) setDetailsOpen(true);
  }, []);

  const pickManifest = useCallback(async (f: File | null | undefined) => {
    if (!f) {
      setManifestText("");
      setManifestName(null);
      setManifestErrors([]);
      return;
    }
    const lower = f.name.toLowerCase();
    if (!lower.endsWith(".csv") && !lower.endsWith(".json")) {
      setManifestText("");
      setManifestName(null);
      setManifestErrors(["Manifest must be a .csv or .json file."]);
      if (manifestInputRef.current) manifestInputRef.current.value = "";
      return;
    }
    const text = await f.text();
    setManifestText(text);
    setManifestName(f.name);
  }, []);

  useEffect(() => {
    if (intakeMode !== "batch") {
      setManifestErrors([]);
      return;
    }
    if (manifestText.trim()) {
      setManifestErrors(batchGate.errors);
    } else {
      setManifestErrors([]);
    }
  }, [intakeMode, manifestText, batchGate.errors]);

  const downloadManifestTemplate = useCallback(
    (format: "csv" | "json") => {
      const params = activeTemplate?.parameters || [];
      const paramIds = params.map((p) => p.id);
      const sampleScores = Object.fromEntries(
        params.map((p) => [p.id, p.allow_na ? "" : p.max_points])
      );
      const category = activeTemplate?.category || callCategory || "inbound";

      let body: string;
      let filename: string;
      let mime: string;

      if (format === "csv") {
        const headers = [
          "filename",
          "call_id",
          "officer_id",
          "officer_name",
          "call_category",
          "qacc_overall",
          ...paramIds,
        ];
        const row1 = [
          "call-sample-01.mp3",
          "C-1001",
          "OF-22",
          "Ayesha Khan",
          category,
          "82",
          ...paramIds.map((id) =>
            sampleScores[id] === "" ? "" : String(sampleScores[id])
          ),
        ];
        const row2 = [
          "call-sample-02.mp3",
          "C-1002",
          "OF-22",
          "Ayesha Khan",
          category,
          "76",
          ...paramIds.map((id) => {
            const v = sampleScores[id];
            if (v === "") return "";
            const n = Number(v);
            return String(Number.isFinite(n) ? Math.max(0, n - 1) : v);
          }),
        ];
        const esc = (c: string) =>
          /[",\n]/.test(c) ? `"${c.replace(/"/g, '""')}"` : c;
        body = [headers, row1, row2].map((r) => r.map(esc).join(",")).join("\n") + "\n";
        filename = `qacc-manifest-template-${category}.csv`;
        mime = "text/csv;charset=utf-8";
      } else {
        const sample = [
          {
            filename: "call-sample-01.mp3",
            call_id: "C-1001",
            officer_id: "OF-22",
            officer_name: "Ayesha Khan",
            call_category: category,
            qacc_overall: 82,
            qacc_scores: Object.fromEntries(
              params
                .filter((p) => !p.allow_na)
                .map((p) => [p.id, p.max_points])
            ),
          },
          {
            filename: "call-sample-02.mp3",
            call_id: "C-1002",
            officer_id: "OF-22",
            officer_name: "Ayesha Khan",
            call_category: category,
            qacc_overall: 76,
            qacc_scores: Object.fromEntries(
              params
                .filter((p) => !p.allow_na)
                .map((p) => [p.id, Math.max(0, p.max_points - 1)])
            ),
          },
        ];
        body = JSON.stringify(sample, null, 2) + "\n";
        filename = `qacc-manifest-template-${category}.json`;
        mime = "application/json;charset=utf-8";
      }

      const blob = new Blob([body], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    },
    [activeTemplate, callCategory]
  );

  const afterDeletes = useCallback(
    async (ids: string[], opts?: { fromQueue?: boolean }) => {
      for (const id of ids) deadJobIdsRef.current.add(id);
      if (selectedRunId && ids.includes(selectedRunId)) {
        setSelectedRunId(null);
        setSelectedRun(null);
      }
      if (job?.id && ids.includes(job.id)) setJob(null);
      setSelectedSessionIds((cur) => cur.filter((id) => !ids.includes(id)));
      const remaining = await refreshQueue();
      await refreshRuns();
      await refreshDash();
      if (!remaining || remaining.length === 0) {
        setBusy(false);
        if (opts?.fromQueue) setSessionsTab("completed");
      } else if (opts?.fromQueue) {
        const active = remaining.find((i) => i.status === "running") || remaining[0];
        if (active?.id && !deadJobIdsRef.current.has(active.id)) {
          setJob({
            id: active.id,
            status: active.status || "queued",
            stage: active.stage,
            progress: active.progress,
            message: active.message,
            source_name: active.source_name,
            call_id: active.call_id,
          });
          setBusy(true);
        }
      }
    },
    [selectedRunId, job?.id, refreshRuns, refreshDash, refreshQueue]
  );

  const deleteRun = useCallback(
    (id: string, label?: string, opts?: { fromQueue?: boolean }) => {
      setDeleteConfirm({
        mode: "one",
        id,
        name: label || id,
        fromQueue: opts?.fromQueue,
      });
    },
    []
  );

  const deleteSelectedSessions = useCallback(() => {
    const ids = selectedSessionIds.filter(Boolean);
    if (!ids.length) return;
    setDeleteConfirm({
      mode: "bulk",
      ids,
      fromQueue: sessionsTab === "queue",
    });
  }, [selectedSessionIds, sessionsTab]);

  const cancelDeleteConfirm = useCallback(() => {
    if (deleteBusy) return;
    setDeleteConfirm(null);
  }, [deleteBusy]);

  const executeDeleteConfirm = useCallback(async () => {
    if (!deleteConfirm) return;
    setDeleteBusy(true);
    setError(null);
    try {
      if (deleteConfirm.mode === "one") {
        const { id, fromQueue } = deleteConfirm;
        const res = await fetch(`/api/runs/${id}`, { method: "DELETE" });
        if (!res.ok) {
          const data = await res.json().catch(() => ({}));
          throw new Error(data.detail || "Delete failed");
        }
        await afterDeletes([id], { fromQueue });
      } else {
        const { ids, fromQueue } = deleteConfirm;
        setBulkBusy(true);
        const res = await fetch("/api/runs/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ids }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Bulk delete failed");
        const deleted: string[] = Array.isArray(data.deleted) ? data.deleted : ids;
        await afterDeletes(deleted, { fromQueue });
        if (Array.isArray(data.errors) && data.errors.length) {
          setError(`Deleted ${deleted.length}; ${data.errors.length} failed`);
        }
      }
      setDeleteConfirm(null);
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : deleteConfirm.mode === "bulk"
            ? "Bulk delete failed"
            : "Delete failed"
      );
      setDeleteConfirm(null);
    } finally {
      setDeleteBusy(false);
      setBulkBusy(false);
    }
  }, [deleteConfirm, afterDeletes]);

  const deleteDialogCopy = useMemo(() => {
    if (!deleteConfirm) {
      return { title: "", message: "", confirmLabel: "Delete" };
    }
    if (deleteConfirm.mode === "one") {
      const { name, fromQueue } = deleteConfirm;
      return fromQueue
        ? {
            title: "Remove from queue",
            message: `Remove “${name}” from the queue and delete its data? This cannot be undone.`,
            confirmLabel: "Remove",
          }
        : {
            title: "Delete session",
            message: `Delete session “${name}”? This cannot be undone.`,
            confirmLabel: "Delete",
          };
    }
    const { ids, fromQueue } = deleteConfirm;
    const n = ids.length;
    return fromQueue
      ? {
          title: "Remove queued sessions",
          message: `Remove ${n} queued session${n === 1 ? "" : "s"} and delete their data? This cannot be undone.`,
          confirmLabel: "Remove",
        }
      : {
          title: "Delete sessions",
          message: `Delete ${n} session${n === 1 ? "" : "s"}? This cannot be undone.`,
          confirmLabel: "Delete",
        };
  }, [deleteConfirm]);

  const toggleSessionSelect = useCallback((id: string) => {
    setSelectedSessionIds((cur) =>
      cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]
    );
  }, []);

  function applySessionsPageSize(raw: string) {
    const n = Number.parseInt(raw, 10);
    if (!Number.isFinite(n)) {
      setSessionsPageSizeDraft(String(sessionsPageSize));
      return;
    }
    const next = Math.min(
      SESSIONS_MAX_PAGE_SIZE,
      Math.max(SESSIONS_MIN_PAGE_SIZE, n)
    );
    setSessionsPageSize(next);
    setSessionsPageSizeDraft(String(next));
    setSessionsPage(1);
  }

  function applySessionsPageJump(raw: string, total: number) {
    const n = Number.parseInt(raw, 10);
    if (!Number.isFinite(n)) {
      setSessionsPageDraft(String(sessionsPage));
      return;
    }
    const next = Math.min(Math.max(1, total), Math.max(1, n));
    setSessionsPage(next);
    setSessionsPageDraft(String(next));
  }

  const sessionsTotalPages = Math.max(1, Math.ceil(runs.length / sessionsPageSize));
  const sessionsSafePage = Math.min(sessionsPage, sessionsTotalPages);
  const sessionsStart = (sessionsSafePage - 1) * sessionsPageSize;
  const completedPageRows = runs.slice(sessionsStart, sessionsStart + sessionsPageSize);
  const sessionsFrom = runs.length === 0 ? 0 : sessionsStart + 1;
  const sessionsTo = Math.min(sessionsStart + sessionsPageSize, runs.length);

  useEffect(() => {
    if (sessionsPage !== sessionsSafePage) setSessionsPage(sessionsSafePage);
  }, [sessionsPage, sessionsSafePage]);

  useEffect(() => {
    setSessionsPageDraft(String(sessionsSafePage));
  }, [sessionsSafePage]);

  function buildQaccScores(): Record<string, number | { outcome: string; score: null }> {
    const out: Record<string, number | { outcome: string; score: null }> = {};
    for (const p of activeTemplate?.parameters || []) {
      const t = (paramScores[p.id] || "").trim();
      if (t === "") {
        if (p.allow_na) out[p.id] = { outcome: "not_applicable", score: null };
        continue;
      }
      const n = Number(t);
      if (!Number.isNaN(n)) out[p.id] = n;
    }
    return out;
  }

  async function onAnalyze() {
    if (!canRun) return;
    if (intakeMode === "batch" && !batchGate.ok) {
      setError(batchGate.errors[0] || "Batch intake incomplete");
      return;
    }
    if (intakeMode === "single") {
      if (!officerId.trim()) {
        setError("Officer ID is required");
        return;
      }
      if (!officerName.trim()) {
        setError("Officer name is required");
        return;
      }
    }
    setError(null);
    setBusy(true);
    setBatch(null);
    setSelectedRunId(null);
    setSelectedRun(null);
    deadJobIdsRef.current.clear();
    setTab("analyze");
    setSessionsTab("queue");

    try {
      if (intakeMode === "batch") {
        const body = new FormData();
        for (const f of batchFiles) body.append("files", f);
        if (manifestText.trim()) body.append("manifest", manifestText.trim());
        body.append("stt_engine", stt);
        body.append("llm_model", llm);
        body.append("officer_id", officerId.trim());
        body.append("officer_name", officerName.trim());
        body.append("call_category", callCategory);
        if (qaccOverall.trim() !== "") body.append("qacc_overall", qaccOverall.trim());
        body.append("qacc_scores", JSON.stringify(buildQaccScores()));
        body.append("force_stt", forceStt ? "true" : "false");
        body.append("require_complete_intake", "true");
        const res = await fetch("/api/analyze-batch", { method: "POST", body });
        const data = await res.json();
        if (!res.ok) {
          const detail = data.detail;
          throw new Error(
            Array.isArray(detail)
              ? detail.map((d: { msg?: string }) => d.msg || String(d)).join("; ")
              : detail || "Batch upload failed"
          );
        }
        setBatch({
          id: data.batch_id,
          status: "queued",
          message: `Queued ${data.total} calls`,
          total: data.total,
          progress: 0,
          job_ids: data.job_ids,
        });
        const firstId = (data.job_ids || [])[0];
        if (firstId) {
          setJob({ id: firstId, status: "queued", message: `Queued ${data.total} calls`, progress: 0 });
        }
        await refreshQueue();
        return;
      }

      if (!file) return;
      const body = new FormData();
      body.append("file", file);
      body.append("stt_engine", stt);
      body.append("llm_model", llm);
      body.append("call_id", callId.trim() || file.name.replace(/\.[^.]+$/, ""));
      body.append("officer_id", officerId.trim() || "unknown");
      body.append("officer_name", officerName.trim());
      body.append("call_category", callCategory);
      if (qaccOverall.trim() !== "") body.append("qacc_overall", qaccOverall.trim());
      body.append("qacc_scores", JSON.stringify(buildQaccScores()));
      body.append("force_stt", forceStt ? "true" : "false");
      const res = await fetch("/api/analyze", { method: "POST", body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setJob({
        id: data.job_id,
        status: "queued",
        message: data.message || "Queued",
        progress: 0,
      });
      await refreshQueue();
    } catch (e) {
      setBusy(false);
      setError(e instanceof Error ? e.message : "Request failed");
    }
  }

  const viewing = selectedRun?.status === "done" ? selectedRun : job?.status === "done" ? job : null;
  const stageLabel = STAGES[job?.stage || job?.status || ""] || job?.message || "";
  const displayName =
    viewing?.result?.source_name ||
    viewing?.source_name ||
    viewing?.result?.file ||
    "—";

  useEffect(() => {
    if (!isMobile || !selectedRunId || !viewing?.result || viewing.id !== selectedRunId) return;
    const el = accordionRef.current;
    if (!el) return;
    const t = window.setTimeout(() => {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 80);
    return () => window.clearTimeout(t);
  }, [isMobile, selectedRunId, viewing?.id, viewing?.result]);

  useEffect(() => {
    if (busy) setIntakeOpen(true);
  }, [busy]);

  useEffect(() => {
    if (selectedRunId || queueItems.length > 0 || busy) setSessionsOpen(true);
  }, [selectedRunId, queueItems.length, busy]);

  useEffect(() => {
    setSelectedSessionIds([]);
  }, [sessionsTab]);

  const intakeExpanded = !isMobile || intakeOpen;

  const reportNode = viewing?.result ? (
    <div key={viewing.id} className="report-enter">
      <CallReport
        result={viewing.result}
        sttOptions={sttOptions}
        llmOptions={llmOptions}
        displayName={displayName}
        jobId={viewing.id}
        onReviewed={(data) => {
          const j = data as Job;
          setSelectedRun(j);
          setJob(j);
          refreshRuns();
          refreshDash();
        }}
      />
    </div>
  ) : null;

  return (
    <>
    <Layout
      tab={tab}
      apiOk={apiOk}
      onTab={(next) => {
        setTab(next);
        if (next === "dashboard") refreshDash();
      }}
    >
      {tab === "dashboard" ? (
        <Dashboard
          data={dash}
          error={dashError}
          onRetry={refreshDash}
          selectedId={selectedRunId}
          onOpenRun={(id) => {
            setSelectedRunId(id);
            setTab("analyze");
          }}
          onDeleteRun={deleteRun}
          onEvaluate={() => setTab("analyze")}
        />
      ) : tab === "settings" ? (
        <Settings
          sttOptions={sttOptions}
          llmOptions={llmOptions}
          stt={stt}
          llm={llm}
          forceStt={forceStt}
          templates={templates}
          onStt={(id) => {
            if (id === LOCKED_STT_ID) setStt(id);
          }}
          onLlm={(id) => {
            if (id === LOCKED_LLM_ID) setLlm(id);
          }}
          onForceStt={setForceStt}
          onCriteriaChanged={() => refreshOptions()}
        />
      ) : (
        <div className="analyze-layout">
          <aside className={`side-panel card${intakeExpanded ? " intake-expanded" : " intake-collapsed"}`}>
            {isMobile ? (
              <button
                type="button"
                className="intake-toggle"
                aria-expanded={intakeExpanded}
                onClick={() => setIntakeOpen((v) => !v)}
              >
                <div className="card-head intake-toggle-head">
                  <div className="intake-toggle-titles">
                    <h2>Intake</h2>
                  </div>
                  <span className="intake-toggle-action">
                    {intakeOpen ? "Hide" : "New"}
                  </span>
                </div>
              </button>
            ) : (
              <div className="card-head">
                <h2>Intake</h2>
              </div>
            )}

            <div className="intake-body" hidden={!intakeExpanded}>
            <div className="intake-mode" role="tablist" aria-label="Intake mode">
              <button
                type="button"
                className={intakeMode === "single" ? "mode-tab active" : "mode-tab"}
                onClick={() => setIntakeMode("single")}
              >
                Single
              </button>
              <button
                type="button"
                className={intakeMode === "batch" ? "mode-tab active" : "mode-tab"}
                onClick={() => setIntakeMode("batch")}
              >
                Batch
              </button>
            </div>

            {intakeMode === "single" ? (
              <div className="field">
                <span>Call recording</span>
                <div
                  className={`upload-zone ${dragOver ? "drag" : ""} ${file ? "has-file" : ""}`}
                  onDragEnter={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    pickFile(e.dataTransfer.files?.[0]);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.webm"
                    className="upload-input"
                    onChange={(e) => pickFile(e.target.files?.[0])}
                  />
                  <div className="upload-icon" aria-hidden>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                      <path d="M12 16V5" />
                      <path d="m8 9 4-4 4 4" />
                      <path d="M4 18h16" />
                    </svg>
                  </div>
                  {file ? (
                    <div className="upload-meta">
                      <strong className="upload-name">{file.name}</strong>
                      <em>{formatBytes(file.size)}</em>
                    </div>
                  ) : (
                    <div className="upload-meta">
                      <strong>Drop audio or browse</strong>
                      <em>MP3, WAV, M4A…</em>
                    </div>
                  )}
                  <span className="upload-cta">{file ? "Replace" : "Browse"}</span>
                </div>
                {file ? (
                  <button
                    type="button"
                    className="linkish clear-file"
                    onClick={(e) => {
                      e.stopPropagation();
                      setFile(null);
                      if (fileInputRef.current) fileInputRef.current.value = "";
                    }}
                  >
                    Clear selection
                  </button>
                ) : null}
              </div>
            ) : (
              <div className="field">
                <span>Sample recordings</span>
                <div
                  className={`upload-zone ${dragOver ? "drag" : ""} ${batchFiles.length ? "has-file" : ""}`}
                  onDragEnter={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    pickBatchFiles(e.dataTransfer.files);
                  }}
                  onClick={() => batchInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      batchInputRef.current?.click();
                    }
                  }}
                >
                  <input
                    ref={batchInputRef}
                    type="file"
                    multiple
                    accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.webm"
                    className="upload-input"
                    onChange={(e) => pickBatchFiles(e.target.files)}
                  />
                  <div className="upload-icon" aria-hidden>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                      <path d="M12 16V5" />
                      <path d="m8 9 4-4 4 4" />
                      <path d="M4 18h16" />
                    </svg>
                  </div>
                  {batchFiles.length ? (
                    <div className="upload-meta">
                      <strong className="upload-name">{batchFiles.length} files</strong>
                      <em>Sequential run</em>
                    </div>
                  ) : (
                    <div className="upload-meta">
                      <strong>Drop audio files</strong>
                      <em>MP3, WAV, M4A…</em>
                    </div>
                  )}
                  <span className="upload-cta">{batchFiles.length ? "Replace" : "Browse"}</span>
                </div>
                {batchFiles.length ? (
                  <ul className="batch-file-list">
                    {batchFiles.map((f) => (
                      <li key={`${f.name}-${f.size}`}>
                        <span>{f.name}</span>
                        <em>{formatBytes(f.size)}</em>
                      </li>
                    ))}
                  </ul>
                ) : null}
                <div className="manifest-block">
                  <div className="manifest-row">
                    <button
                      type="button"
                      className="linkish"
                      onClick={() => manifestInputRef.current?.click()}
                    >
                      {manifestName ? `Manifest: ${manifestName}` : "Manifest (optional)"}
                    </button>
                    <input
                      ref={manifestInputRef}
                      type="file"
                      accept=".csv,.json,text/csv,application/json"
                      className="upload-input"
                      onChange={(e) => pickManifest(e.target.files?.[0])}
                    />
                    {manifestName ? (
                      <button
                        type="button"
                        className="linkish clear-manifest"
                        onClick={() => {
                          setManifestText("");
                          setManifestName(null);
                          setManifestErrors([]);
                          if (manifestInputRef.current) manifestInputRef.current.value = "";
                        }}
                      >
                        Clear
                      </button>
                    ) : null}
                  </div>
                  <div className="manifest-templates">
                    <button
                      type="button"
                      className="linkish"
                      onClick={() => downloadManifestTemplate("csv")}
                    >
                      CSV template
                    </button>
                    <span className="manifest-sep" aria-hidden>
                      ·
                    </span>
                    <button
                      type="button"
                      className="linkish"
                      onClick={() => downloadManifestTemplate("json")}
                    >
                      JSON template
                    </button>
                  </div>
                </div>

                {manifestErrors.length ? (
                  <ul className="field-error-list" aria-live="polite">
                    {manifestErrors.slice(0, 8).map((e) => (
                      <li key={e}>{e}</li>
                    ))}
                    {manifestErrors.length > 8 ? (
                      <li>…and {manifestErrors.length - 8} more</li>
                    ) : null}
                  </ul>
                ) : null}
                {!manifestText.trim() && batchFiles.length > 0 && !batchGate.ok ? (
                  <p className="hint">Complete metadata below or attach a manifest.</p>
                ) : null}
              </div>
            )}

            <div className={`intake-details${detailsOpen ? " open" : ""}`}>
              <button
                type="button"
                className="intake-details-trigger"
                aria-expanded={detailsOpen}
                onClick={() => setDetailsOpen((v) => !v)}
              >
                <span className="intake-details-titles">
                  <strong>Metadata &amp; scores</strong>
                  <em>
                    {intakeMode === "batch" ? "Defaults · QACC · run" : "Call · QACC · run"}
                  </em>
                </span>
                <span className="intake-details-arrow" aria-hidden>
                  <svg viewBox="0 0 16 16" width="14" height="14" fill="none">
                    <path
                      d={detailsOpen ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"}
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </span>
              </button>

              <div className="intake-details-panel" aria-hidden={!detailsOpen}>
                <div className="intake-details-body">
                  <div className="intake-section intake-section-first">
                    <p className="intake-section-label">
                      {intakeMode === "batch" ? "Defaults" : "Metadata"}
                    </p>
                    {intakeMode === "single" ? (
                      <label className="field">
                        <span>Call ID</span>
                        <input
                          value={callId}
                          onChange={(e) => setCallId(e.target.value)}
                          placeholder="Optional"
                        />
                      </label>
                    ) : null}

                    <label className="field">
                      <span>Officer ID</span>
                      <input
                        value={officerId}
                        onChange={(e) => setOfficerId(e.target.value)}
                        placeholder="Required"
                      />
                    </label>

                    <label className="field">
                      <span>Officer name</span>
                      <input
                        value={officerName}
                        onChange={(e) => setOfficerName(e.target.value)}
                        placeholder="Required"
                      />
                    </label>

                    <label className="field">
                      <span>Call category</span>
                      <select
                        value={callCategory}
                        onChange={(e) => setCallCategory(e.target.value)}
                      >
                        {templates.map((t) => (
                          <option key={t.category} value={t.category}>
                            {t.label}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <div className="intake-section">
                    <p className="intake-section-label">QACC scores</p>
                    <label className="field">
                      <span>Overall (0–100)</span>
                      <input
                        type="text"
                        inputMode="decimal"
                        value={qaccOverall}
                        onChange={(e) => {
                          const next = acceptScore(e.target.value, 100);
                          if (next === null) {
                            setScoreHint("Overall score must be between 0 and 100");
                            return;
                          }
                          setScoreHint(null);
                          setQaccOverall(next);
                        }}
                        placeholder="0–100"
                      />
                    </label>

                    <div className="param-scores">
                      <div className="card-head tight">
                        <h2>Parameter scores</h2>
                        <button
                          type="button"
                          className="linkish"
                          onClick={() => {
                            setParamScores(fullCreditScores(activeTemplate));
                            setScoreHint(null);
                          }}
                        >
                          Full credit
                        </button>
                      </div>
                      {activeTemplate?.parameters.map((p) => (
                        <label className="field compact" key={p.id}>
                          <span>
                            {p.name} <em>(max {p.max_points})</em>
                          </span>
                          <input
                            type="text"
                            inputMode="decimal"
                            value={paramScores[p.id] ?? ""}
                            onChange={(e) => {
                              const next = acceptScore(e.target.value, p.max_points);
                              if (next === null) {
                                setScoreHint(`${p.name}: max is ${p.max_points}`);
                                return;
                              }
                              setScoreHint(null);
                              setParamScores((s) => ({ ...s, [p.id]: next }));
                            }}
                            placeholder={p.allow_na ? "blank = N/A" : `0–${p.max_points}`}
                          />
                        </label>
                      ))}
                      {scoreHint ? <p className="field-error">{scoreHint}</p> : null}
                    </div>
                  </div>

                  <button className="run" type="button" disabled={!canRun} onClick={onAnalyze}>
                    {queueBusy
                      ? intakeMode === "batch"
                        ? `Add batch to queue (${batchFiles.length || 0})`
                        : "Add to queue"
                      : intakeMode === "batch"
                        ? `Run batch (${batchFiles.length || 0})`
                        : "Run secondary evaluation"}
                  </button>

                  {queueBusy ||
                  (job &&
                    job.status !== "done" &&
                    job.status !== "error" &&
                    job.status !== "cancelled") ? (
                    <div className="progress" aria-live="polite">
                      <div className="bar">
                        <i
                          style={{
                            width: `${Math.round((job?.progress || batch?.progress || 0.05) * 100)}%`,
                          }}
                        />
                      </div>
                      <p>
                        {batch
                          ? batch.message || `Batch ${Math.round((batch.progress || 0) * 100)}%`
                          : stageLabel || "Starting…"}
                        {queueItems.length > 1 ? ` · ${queueItems.length} in queue` : ""}
                      </p>
                    </div>
                  ) : null}

                  {error ? <p className="error">{error}</p> : null}
                </div>
              </div>
            </div>
            </div>

            <div className={`side-runs intake-details${sessionsOpen ? " open" : ""}`}>
              <button
                type="button"
                className="intake-details-trigger"
                aria-expanded={sessionsOpen}
                onClick={() => setSessionsOpen((v) => !v)}
              >
                <span className="intake-details-titles">
                  <strong>Sessions</strong>
                  <em>
                    {sessionsTab === "queue"
                      ? `${queueItems.length} in queue`
                      : `${runs.length} completed`}
                  </em>
                </span>
                <span className="intake-details-arrow" aria-hidden>
                  <svg viewBox="0 0 16 16" width="14" height="14" fill="none">
                    <path
                      d={sessionsOpen ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"}
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </span>
              </button>

              <div className="intake-details-panel" aria-hidden={!sessionsOpen}>
                <div className="intake-details-body sessions-fold-body">
                  <div className="sessions-mode" role="tablist" aria-label="Sessions view">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={sessionsTab === "completed"}
                      className={sessionsTab === "completed" ? "mode-tab active" : "mode-tab"}
                      onClick={() => setSessionsTab("completed")}
                    >
                      Completed{runs.length ? ` (${runs.length})` : ""}
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={sessionsTab === "queue"}
                      className={sessionsTab === "queue" ? "mode-tab active" : "mode-tab"}
                      onClick={() => setSessionsTab("queue")}
                    >
                      Queue{queueItems.length ? ` (${queueItems.length})` : ""}
                    </button>
                  </div>
                  {(() => {
                    const pageIds =
                      sessionsTab === "completed"
                        ? completedPageRows.map((r) => r.id)
                        : queueItems.map((r) => r.id);
                    const listLen =
                      sessionsTab === "completed" ? runs.length : queueItems.length;
                    const allSelected =
                      pageIds.length > 0 &&
                      pageIds.every((id) => selectedSessionIds.includes(id));
                    const someSelected = selectedSessionIds.length > 0;
                    return listLen > 0 ? (
                      <div className="sessions-bulk-bar">
                        <label className="sessions-select-all">
                          <input
                            type="checkbox"
                            checked={allSelected}
                            disabled={bulkBusy}
                            onChange={() =>
                              setSelectedSessionIds((cur) =>
                                allSelected
                                  ? cur.filter((id) => !pageIds.includes(id))
                                  : Array.from(new Set([...cur, ...pageIds]))
                              )
                            }
                          />
                          <span>
                            {allSelected
                              ? sessionsTab === "completed"
                                ? "Clear page"
                                : "Clear"
                              : sessionsTab === "completed"
                                ? "Select page"
                                : "Select all"}
                          </span>
                        </label>
                        {someSelected ? (
                          <button
                            type="button"
                            className="linkish danger"
                            disabled={bulkBusy}
                            onClick={() => deleteSelectedSessions()}
                          >
                            {bulkBusy
                              ? "Deleting…"
                              : `Delete selected (${selectedSessionIds.length})`}
                          </button>
                        ) : null}
                      </div>
                    ) : null;
                  })()}
                  {sessionsTab === "completed" ? (
                    <>
                      {runsError ? <p className="error">{runsError}</p> : null}
                      {runs.length === 0 && !runsError ? (
                        <p className="empty">No completed sessions yet.</p>
                      ) : (
                        <>
                          <ul className="run-list">
                            {completedPageRows.map((r) => {
                              const open = r.id === selectedRunId;
                              const isDone = !r.status || r.status === "done";
                              const ready =
                                isMobile && open && viewing?.id === r.id && !!viewing.result;
                              const loading = isMobile && open && isDone && !ready;
                              const checked = selectedSessionIds.includes(r.id);
                              return (
                                <li
                                  key={r.id}
                                  className={open ? "run-list-item open" : "run-list-item"}
                                >
                                  <div className={open ? "run-item active" : "run-item"}>
                                    <label className="run-select">
                                      <input
                                        type="checkbox"
                                        checked={checked}
                                        disabled={bulkBusy}
                                        onChange={() => toggleSessionSelect(r.id)}
                                        onClick={(e) => e.stopPropagation()}
                                        aria-label={`Select ${r.call_id || r.source_name}`}
                                      />
                                    </label>
                                    <button
                                      type="button"
                                      className="run-item-main"
                                      aria-expanded={open}
                                      onClick={() => {
                                        if (!isDone) return;
                                        setSelectedRunId((cur) =>
                                          cur === r.id ? null : r.id
                                        );
                                      }}
                                    >
                                      <span className="run-name">
                                        {r.call_id || r.source_name}
                                      </span>
                                      {r.batch_label ||
                                      (r.batch_id && r.batch_index && r.batch_total) ? (
                                        <span className="run-meta run-meta-batch">
                                          {r.batch_label ||
                                            `Batch · ${r.batch_index}/${r.batch_total}`}
                                        </span>
                                      ) : null}
                                      <span className="run-meta">
                                        {r.classification_label || r.classification || "—"}
                                      </span>
                                      <span className="run-meta run-meta-scores">
                                        QACC {r.qacc_overall ?? "—"} → AI {r.ai_overall ?? "—"}
                                      </span>
                                      {r.processing_label ? (
                                        <span
                                          className="run-meta"
                                          title="Active processing time (excludes queue wait)"
                                        >
                                          {r.processing_label}
                                        </span>
                                      ) : null}
                                    </button>
                                    <IconButton
                                      label={`Delete ${r.source_name}`}
                                      tone="danger"
                                      className="run-delete"
                                      onClick={() => deleteRun(r.id, r.source_name)}
                                    >
                                      <TrashIcon />
                                    </IconButton>
                                  </div>
                                  {ready ? (
                                    <div className="run-accordion" ref={accordionRef}>
                                      {reportNode}
                                    </div>
                                  ) : loading ? (
                                    <div
                                      className="run-accordion run-accordion-loading"
                                      ref={accordionRef}
                                    >
                                      <div className="skeleton-report" aria-busy="true" aria-label="Loading report" />
                                      <div className="skeleton-report-line" />
                                      <div className="skeleton-report-line short" />
                                    </div>
                                  ) : null}
                                </li>
                              );
                            })}
                          </ul>
                          <div className="sessions-pager">
                            <span className="sessions-pager-meta">
                              {sessionsFrom}–{sessionsTo} of {runs.length}
                            </span>
                            <div className="sessions-pager-actions">
                              <label className="sessions-pager-size">
                                <span>Per page</span>
                                <input
                                  type="number"
                                  className="sessions-pager-size-input"
                                  min={SESSIONS_MIN_PAGE_SIZE}
                                  max={SESSIONS_MAX_PAGE_SIZE}
                                  step={1}
                                  value={sessionsPageSizeDraft}
                                  onChange={(e) =>
                                    setSessionsPageSizeDraft(e.target.value)
                                  }
                                  onBlur={() =>
                                    applySessionsPageSize(sessionsPageSizeDraft)
                                  }
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") e.currentTarget.blur();
                                  }}
                                  aria-label="Sessions per page"
                                />
                              </label>
                              <button
                                type="button"
                                className="btn-secondary sessions-pager-btn"
                                disabled={sessionsSafePage <= 1}
                                onClick={() =>
                                  setSessionsPage((p) => Math.max(1, p - 1))
                                }
                              >
                                Prev
                              </button>
                              <label className="sessions-pager-page">
                                <input
                                  type="number"
                                  className="sessions-pager-page-input"
                                  min={1}
                                  max={sessionsTotalPages}
                                  step={1}
                                  value={sessionsPageDraft}
                                  onChange={(e) =>
                                    setSessionsPageDraft(e.target.value)
                                  }
                                  onBlur={() =>
                                    applySessionsPageJump(
                                      sessionsPageDraft,
                                      sessionsTotalPages
                                    )
                                  }
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") e.currentTarget.blur();
                                  }}
                                  aria-label="Go to page"
                                />
                                <span>/ {sessionsTotalPages}</span>
                              </label>
                              <button
                                type="button"
                                className="btn-secondary sessions-pager-btn"
                                disabled={sessionsSafePage >= sessionsTotalPages}
                                onClick={() =>
                                  setSessionsPage((p) =>
                                    Math.min(sessionsTotalPages, p + 1)
                                  )
                                }
                              >
                                Next
                              </button>
                            </div>
                          </div>
                        </>
                      )}
                    </>
                  ) : (
                    <>
                      {queueItems.length === 0 ? (
                        <p className="empty">Queue is clear — nothing waiting.</p>
                      ) : (
                        <ul className="run-list">
                          {queueItems.map((r) => {
                            const active = job?.id === r.id;
                            const checked = selectedSessionIds.includes(r.id);
                            const stageText =
                              r.status === "running"
                                ? STAGES[r.stage || ""] || r.message || "Running"
                                : r.queue_position
                                  ? `Queued · #${r.queue_position}`
                                  : r.message || "Queued";
                            return (
                              <li key={r.id} className="run-list-item">
                                <div className={active ? "run-item active" : "run-item"}>
                                  <label className="run-select">
                                    <input
                                      type="checkbox"
                                      checked={checked}
                                      disabled={bulkBusy}
                                      onChange={() => toggleSessionSelect(r.id)}
                                      onClick={(e) => e.stopPropagation()}
                                      aria-label={`Select ${r.call_id || r.source_name}`}
                                    />
                                  </label>
                                  <button
                                    type="button"
                                    className="run-item-main"
                                    onClick={() => {
                                      setSelectedRunId(null);
                                      setSelectedRun(null);
                                      setJob({
                                        id: r.id,
                                        status: r.status || "queued",
                                        stage: r.stage,
                                        progress: r.progress,
                                        message: r.message,
                                        source_name: r.source_name,
                                        call_id: r.call_id,
                                      });
                                      setBusy(true);
                                    }}
                                  >
                                    <span className="run-name">
                                      {r.call_id || r.source_name}
                                    </span>
                                    {r.batch_label ||
                                    (r.batch_id && r.batch_index && r.batch_total) ? (
                                      <span className="run-meta run-meta-batch">
                                        {r.batch_label ||
                                          `Batch · ${r.batch_index}/${r.batch_total}`}
                                      </span>
                                    ) : null}
                                    <span className="run-meta">{stageText}</span>
                                    <span className="run-meta run-meta-scores">
                                      QACC {r.qacc_overall ?? "—"} → AI {r.ai_overall ?? "—"}
                                    </span>
                                  </button>
                                  <IconButton
                                    label={`Remove ${r.source_name} from queue`}
                                    tone="danger"
                                    className="run-delete"
                                    onClick={() =>
                                      deleteRun(r.id, r.source_name, { fromQueue: true })
                                    }
                                  >
                                    <TrashIcon />
                                  </IconButton>
                                </div>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          </aside>

          {!isMobile || (batch && (batch.items?.length || batch.total)) ? (
            <div className="report-pane">
              {batch && (batch.items?.length || batch.total) ? (
                <section className="card batch-progress-card">
                  <div className="card-head">
                    <h2>Batch</h2>
                    <span>
                      {batch.completed ?? 0}/{batch.total ?? batch.job_ids?.length ?? 0} ·{" "}
                      {batch.status}
                    </span>
                  </div>
                  <div className="progress" aria-live="polite">
                    <div className="bar">
                      <i style={{ width: `${Math.round((batch.progress || 0) * 100)}%` }} />
                    </div>
                    <p>{batch.message || "Queued…"}</p>
                  </div>
                  <ul className="batch-item-list">
                    {(batch.items || []).map((item) => (
                      <li key={item.job_id}>
                        <button
                          type="button"
                          className={
                            item.job_id === selectedRunId ? "batch-item active" : "batch-item"
                          }
                          disabled={item.status !== "done"}
                          onClick={() => {
                            if (item.status === "done") {
                              setSelectedRunId((cur) =>
                                cur === item.job_id ? null : item.job_id
                              );
                            }
                          }}
                        >
                          <strong>{item.call_id || item.source_name || item.job_id}</strong>
                          <span>
                            {item.status || "queued"}
                            {item.stage && item.status === "running" ? ` · ${item.stage}` : ""}
                            {item.classification ? ` · ${item.classification}` : ""}
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              ) : null}

              {!isMobile && reportNode
                ? reportNode
                : !isMobile && !batch ? (
                    <section className="card empty-state reveal">
                      <h2>No session selected</h2>
                      <p>Upload a call or open one from All calls.</p>
                    </section>
                  ) : null}
            </div>
          ) : null}
        </div>
      )}
    </Layout>
      <ConfirmDialog
        open={!!deleteConfirm}
        title={deleteDialogCopy.title}
        message={deleteDialogCopy.message}
        confirmLabel={deleteDialogCopy.confirmLabel}
        busy={deleteBusy}
        onCancel={cancelDeleteConfirm}
        onConfirm={() => void executeDeleteConfirm()}
      />
  </>
  );
}

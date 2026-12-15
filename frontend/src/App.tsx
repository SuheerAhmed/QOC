import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import CallReport from "./CallReport";
import ConfirmDialog from "./ConfirmDialog";
import Dashboard from "./Dashboard";
import IconButton, { TrashIcon } from "./IconButton";
import Directory from "./Directory";
import Layout, { type Tab } from "./Layout";
import { appPathname, withBase, apiFetch } from "./publicPath";

function pageFromPath(path: string): { tab: Tab; runId: string | null } {
  const parts = appPathname(path).split("/").filter(Boolean);
  if (parts[0] === "evaluate") return { tab: "analyze", runId: parts[1] ? decodeURIComponent(parts[1]) : null };
  if (parts[0] === "settings") return { tab: "settings", runId: null };
  if (parts[0] === "directory") return { tab: "directory", runId: null };
  return { tab: "dashboard", runId: null };
}

function pathForPage(tab: Tab, runId: string | null): string {
  if (tab === "settings") return withBase("/settings");
  if (tab === "directory") return withBase("/directory");
  if (tab === "analyze") return withBase(runId ? `/evaluate/${encodeURIComponent(runId)}` : "/evaluate");
  return withBase("/dashboard");
}

const openedPage = pageFromPath(window.location.pathname);
import Login from "./Login";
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
  reevaluation: "Quality scoring",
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

function AgentMenu({
  value,
  options,
  onChange,
}: {
  value: string;
  options: { id: string; name: string }[];
  onChange: (id: string, name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const current = options.find((agent) => agent.id === value)?.name || "Select an agent";

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: globalThis.MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className={`filter-menu field-menu${open ? " open" : ""}${value ? " active" : ""}`} ref={rootRef}>
      <button
        type="button"
        className="filter-menu-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Agent"
        onClick={() => setOpen((currentOpen) => !currentOpen)}
      >
        <span>{current}</span>
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden>
          <path
            d={open ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"}
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </button>
      {open ? (
        <ul className="filter-menu-list" role="listbox" aria-label="Agent">
          {options.map((agent) => (
            <li key={agent.id}>
              <button
                type="button"
                role="option"
                aria-selected={agent.id === value}
                className={agent.id === value ? "active" : undefined}
                onClick={() => {
                  onChange(agent.id, agent.name);
                  setOpen(false);
                }}
              >
                {agent.name}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export default function App() {
  const isMobile = useMobileLayout(860);
  const [tab, setTab] = useState<Tab>(openedPage.tab);
  const [apiOk, setApiOk] = useState<boolean | null>(null);
  const [accessGate, setAccessGate] = useState<"loading" | "open" | "signin">("loading");
  const [accessRole, setAccessRole] = useState<string | null>(null);
  const [accessName, setAccessName] = useState<string | null>(null);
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
  const [manifestText] = useState("");
  const [batch, setBatch] = useState<Batch | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const batchInputRef = useRef<HTMLInputElement>(null);
  const accordionRef = useRef<HTMLDivElement>(null);
  const [officerId, setOfficerId] = useState("");
  const [officerName, setOfficerName] = useState("");
  const [roster, setRoster] = useState<{ id: string; name: string }[]>([]);
  const [callCategory, setCallCategory] = useState("inbound");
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
  const [selectedRunId, setSelectedRunId] = useState<string | null>(openedPage.runId);
  const historyReady = useRef(false);
  const [selectedRun, setSelectedRun] = useState<Job | null>(null);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [dash, setDash] = useState<Dash | null>(null);
  const [dashError, setDashError] = useState<string | null>(null);

  useEffect(() => {
    localStorage.setItem(LS_STT, stt);
  }, [stt]);
  useEffect(() => {
    if (llm) localStorage.setItem(LS_LLM, llm);
  }, [llm]);
  useEffect(() => {
    localStorage.setItem(LS_FORCE, forceStt ? "true" : "false");
  }, [forceStt]);

  const noteSignedOut = (res: Response) => {
    if (res.status !== 401) return false;
    setAccessRole(null);
    setAccessName(null);
    setAccessGate("signin");
    return true;
  };

  const refreshRuns = useCallback(async () => {
    try {
      const res = await apiFetch("/api/runs");
      if (noteSignedOut(res)) return;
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
      const res = await apiFetch("/api/queue");
      if (noteSignedOut(res)) return null;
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
      const res = await apiFetch("/api/dashboard");
      if (noteSignedOut(res)) return;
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
      const r = await apiFetch("/api/options");
      if (noteSignedOut(r)) return;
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
    } catch {
      setApiOk(false);
      if (initDefaults) {
        setError("Could not reach API. Start uvicorn on port 8000.");
      }
    }
  }, []);

  useEffect(() => {
    if (accessGate !== "open") return;
    apiFetch("/api/health")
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
  }, [accessGate, refreshRuns, refreshDash, refreshQueue, refreshOptions]);

  useEffect(() => {
    if (accessGate !== "open") return;
    apiFetch("/api/agents")
      .then((res) => (res.ok ? res.json() : { agents: [] }))
      .then((data) => setRoster(Array.isArray(data.agents) ? data.agents : []))
      .catch(() => setRoster([]));
  }, [accessGate]);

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
          const bRes = await apiFetch(`/api/batches/${liveBatch.id}`);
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
          const res = await apiFetch(`/api/jobs/${liveJob.id}`);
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

        const res = await apiFetch(`/api/jobs/${watchId}`);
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
    const onPop = () => {
      const page = pageFromPath(window.location.pathname);
      setTab(page.tab);
      setSelectedRunId(page.runId);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const path = pathForPage(tab, tab === "analyze" ? selectedRunId : null);
    if (window.location.pathname === path) {
      historyReady.current = true;
      return;
    }
    if (!historyReady.current) {
      window.history.replaceState(null, "", path);
      historyReady.current = true;
      return;
    }
    window.history.pushState(null, "", path);
  }, [tab, selectedRunId]);

  useEffect(() => {
    if (
      accessGate === "open" &&
      accessRole &&
      accessRole !== "admin" &&
      (tab === "settings" || tab === "directory")
    ) {
      setTab("dashboard");
    }
  }, [accessGate, accessRole, tab]);

  useEffect(() => {
    if (accessGate !== "open") return;
    if (!selectedRunId) {
      setSelectedRun(null);
      return;
    }
    if (selectedRun?.id === selectedRunId && selectedRun.result) return;
    let cancelled = false;
    (async () => {
      try {
        const res = await apiFetch(`/api/runs/${selectedRunId}`);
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
  }, [accessGate, selectedRunId, selectedRun?.id, selectedRun?.result]);

  const batchGate = useMemo(() => {
    if (intakeMode !== "batch") return { ok: true, errors: [] as string[] };
    if (!batchFiles.length) {
      return { ok: false, errors: ["Select at least one audio file"] };
    }
    if (manifestText.trim()) {
      return validateBatchManifest(manifestText, batchFiles, templates);
    }
    return validateBatchDefaults(callCategory, templates);
  }, [intakeMode, batchFiles, manifestText, callCategory, templates]);

  const agentReady =
    Boolean((officerName || officerId).trim()) ||
    (intakeMode === "batch" && Boolean(manifestText.trim()));

  const canRun = useMemo(() => {
    if (!stt || !llm || !agentReady) return false;
    if (intakeMode === "batch") return batchGate.ok;
    return !!file;
  }, [intakeMode, file, batchGate.ok, stt, llm, agentReady]);

  const queueBusy = queueItems.length > 0 || busy;

  const pickFile = useCallback((f: File | null | undefined) => {
    if (!f) {
      setFile(null);
      return;
    }
    setFile(f);
    setDetailsOpen(true);
  }, []);

  const pickBatchFiles = useCallback((list: FileList | File[] | null | undefined) => {
    if (!list) {
      setBatchFiles([]);
      return;
    }
    const next = Array.from(list).filter((f) => !/\.(csv|json|txt)$/i.test(f.name));
    setBatchFiles(next);
    if (next.length) setDetailsOpen(true);
  }, []);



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
        const res = await apiFetch(`/api/runs/${id}`, { method: "DELETE" });
        if (!res.ok) {
          const data = await res.json().catch(() => ({}));
          throw new Error(data.detail || "Delete failed");
        }
        await afterDeletes([id], { fromQueue });
      } else {
        const { ids, fromQueue } = deleteConfirm;
        setBulkBusy(true);
        const res = await apiFetch("/api/runs/delete", {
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

  async function onAnalyze() {
    if (!canRun) return;
    if (intakeMode === "batch" && !batchGate.ok) {
      setError(batchGate.errors[0] || "Batch intake incomplete");
      return;
    }
    if (!(officerName || officerId).trim() && !(intakeMode === "batch" && manifestText.trim())) {
      setError("Enter the agent name");
      return;
    }
    if (intakeMode === "single" && !callCategory) {
      setError("Call category is required");
      return;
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
        body.append("force_stt", forceStt ? "true" : "false");
        body.append("require_complete_intake", "true");
        const res = await apiFetch("/api/analyze-batch", { method: "POST", body });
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
      body.append("call_id", file.name.replace(/\.[^.]+$/, ""));
      body.append("officer_id", officerId.trim() || officerName.trim());
      body.append("officer_name", officerName.trim() || officerId.trim());
      body.append("call_category", callCategory);
      body.append("force_stt", forceStt ? "true" : "false");
      const res = await apiFetch("/api/analyze", { method: "POST", body });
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

  useEffect(() => {
    apiFetch("/api/access")
      .then((res) => {
        if (!res.ok) throw new Error(String(res.status));
        return res.json();
      })
      .then((data) => {
        if (data.signed_in) {
          setAccessRole(data.role || "reviewer");
          setAccessName(data.name || null);
          setAccessGate("open");
        } else {
          setAccessRole(null);
          setAccessName(null);
          setAccessGate("signin");
        }
      })
      .catch(() => setAccessGate("signin"));
  }, []);

  const intakeExpanded = !isMobile || intakeOpen;

  if (accessGate === "loading") {
    return null;
  }
  if (accessGate === "signin") {
    return (
      <Login
        onDone={(role, name) => {
          setAccessRole(role);
          setAccessName(name);
          setAccessGate("open");
        }}
      />
    );
  }

  const canUpload = accessRole === "admin" || accessRole === "qa" || accessRole === "reviewer";
  const canDelete = accessRole === "admin";
  const reportNode = viewing?.result ? (
    <div key={viewing.id} className="report-enter">
      <CallReport
        result={viewing.result}
        sttOptions={sttOptions}
        llmOptions={llmOptions}
        displayName={displayName}
        jobId={viewing.id}
        notes={viewing.notes || ""}
        onNotes={(notes) => {
          const next = { ...viewing, notes };
          setSelectedRun(next);
          setJob(next);
        }}
      />
    </div>
  ) : null;

  return (
    <>
    <Layout
      tab={tab}
      apiOk={apiOk}
      role={accessRole}
      signedInName={accessName}
      onSignOut={
        accessRole
          ? async () => {
              await apiFetch("/api/access/logout", { method: "POST" });
              setAccessRole(null);
              setAccessName(null);
              setAccessGate("signin");
            }
          : undefined
      }
      onTab={(next) => {
        if (accessRole !== "admin" && (next === "settings" || next === "directory")) return;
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
          onEvaluate={canUpload ? () => setTab("analyze") : undefined}
          canDelete={canDelete}
        />
      ) : tab === "directory" ? (
        <Directory />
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
        <div
          className={`analyze-layout${canUpload ? "" : " analyze-solo"}`}
        >
          {canUpload ? (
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
                    <h2>Upload</h2>
                  </div>
                  <span className="intake-toggle-action">
                    {intakeOpen ? "Hide" : "New"}
                  </span>
                </div>
              </button>
            ) : (
              <div className="card-head">
                <h2>Upload</h2>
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
              </div>
            )}

            <div className="field">
              <span>Agent</span>
              {roster.length ? (
                <AgentMenu
                  value={officerId}
                  options={roster}
                  onChange={(id, name) => {
                    setOfficerId(id);
                    setOfficerName(name);
                  }}
                />
              ) : (
                <input
                  value={officerName}
                  placeholder="Agent name"
                  onChange={(e) => {
                    setOfficerName(e.target.value);
                    setOfficerId(e.target.value);
                  }}
                />
              )}
              {agentReady ? null : (
                <p className="hint">Enter the agent name. A call is not evaluated without it.</p>
              )}
            </div>

            <div className={`intake-details${detailsOpen ? " open" : ""}`}>
              <button
                type="button"
                className="intake-details-trigger"
                aria-expanded={detailsOpen}
                onClick={() => setDetailsOpen((v) => !v)}
              >
                <span className="intake-details-titles">
                  <strong>Run</strong>
                  <em>{intakeMode === "batch" ? "Score the batch" : "Score this call"}</em>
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
                  <button className="run" type="button" disabled={!canRun} onClick={onAnalyze}>
                    {queueBusy
                      ? intakeMode === "batch"
                        ? `Add batch to queue (${batchFiles.length || 0})`
                        : "Add to queue"
                      : intakeMode === "batch"
                        ? `Run batch (${batchFiles.length || 0})`
                        : "Evaluate call"}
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
                    return listLen > 0 && canDelete ? (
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
                                    {canDelete ? (
                                    <label className="run-select">
                                      <input
                                        type="checkbox"
                                        checked={checked}
                                        disabled={bulkBusy}
                                        onChange={() => toggleSessionSelect(r.id)}
                                        onClick={(e) => e.stopPropagation()}
                                        aria-label={`Select ${r.source_name || r.call_id}`}
                                      />
                                    </label>
                                    ) : null}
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
                                        {(r.source_name || r.call_id || "").replace(/\.(mp3|wav|m4a)$/i, "")}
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
                                        AI {r.ai_overall ?? "—"}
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
                                    {canDelete ? (
                                    <IconButton
                                      label={`Delete ${r.source_name}`}
                                      tone="danger"
                                      className="run-delete"
                                      onClick={() => deleteRun(r.id, r.source_name)}
                                    >
                                      <TrashIcon />
                                    </IconButton>
                                    ) : null}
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
                                  {canDelete ? (
                                  <label className="run-select">
                                    <input
                                      type="checkbox"
                                      checked={checked}
                                      disabled={bulkBusy}
                                      onChange={() => toggleSessionSelect(r.id)}
                                      onClick={(e) => e.stopPropagation()}
                                      aria-label={`Select ${r.source_name || r.call_id}`}
                                    />
                                  </label>
                                  ) : null}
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
                                      {(r.source_name || r.call_id || "").replace(/\.(mp3|wav|m4a)$/i, "")}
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
                                      AI {r.ai_overall ?? "—"}
                                    </span>
                                  </button>
                                  {canDelete ? (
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
                                  ) : null}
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
          ) : null}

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
                          <strong>{(item.source_name || item.call_id || item.job_id || "").replace(/\.(mp3|wav|m4a)$/i, "")}</strong>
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

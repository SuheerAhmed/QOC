import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import AnimatedNumber from "./AnimatedNumber";
import { DualScoreChart, MetricBarChart, MetricDonut } from "./charts";
import IconButton, { TrashIcon } from "./IconButton";
import { formatWhen } from "./format";
import { apiFetch, withBase } from "./publicPath";
import type {
  AiHighlightItem,
  AiHighlights,
  Dashboard as Dash,
  RunSummary,
} from "./types";

type RecentSortKey =
  | "call"
  | "agent"
  | "product"
  | "sentiment"
  | "score"
  | "satisfaction"
  | "resolved"
  | "when";

type SortLevel = { key: RecentSortKey; dir: "asc" | "desc" };

const DEFAULT_PAGE_SIZE = 10;
const MIN_PAGE_SIZE = 1;
const MAX_PAGE_SIZE = 500;
const DEFAULT_SORT: SortLevel[] = [{ key: "when", dir: "desc" }];

function mergeOptionNames(preferred: string[], found: string[]): string[] {
  const byKey = new Map<string, string>();
  for (const name of [...preferred, ...found]) {
    const text = name.trim();
    if (!text || text.toLowerCase() === "unclear") continue;
    const key = text.toLowerCase();
    if (!byKey.has(key)) byKey.set(key, text);
  }
  return [...byKey.values()].sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
}

function shownAgent(name?: string | null, id?: string | null): string {
  const text = (name || id || "").trim();
  if (!text || text.toLowerCase() === "unknown") return "—";
  return text;
}

function rollupRows(rows: RunSummary[], labelOf: (row: RunSummary) => string) {
  const grouped = new Map<
    string,
    { calls: number; escalations: number; frustration: number; thanks: number; phrases: Map<string, number> }
  >();
  for (const row of rows) {
    const label = labelOf(row);
    const bucket = grouped.get(label) || {
      calls: 0,
      escalations: 0,
      frustration: 0,
      thanks: 0,
      phrases: new Map<string, number>(),
    };
    bucket.calls += 1;
    if (row.escalation) bucket.escalations += 1;
    if (row.frustration) bucket.frustration += 1;
    if (row.appreciation) bucket.thanks += 1;
    for (const phrase of row.red_flags || []) {
      bucket.phrases.set(phrase, (bucket.phrases.get(phrase) || 0) + 1);
    }
    grouped.set(label, bucket);
  }
  return [...grouped.entries()]
    .map(([name, bucket]) => ({
      name,
      calls: bucket.calls,
      escalations: bucket.escalations,
      frustration: bucket.frustration,
      thanks: bucket.thanks,
      phrases: [...bucket.phrases.entries()]
        .sort((a, b) => b[1] - a[1])
        .map(([phrase, count]) => `${phrase} ${count}`),
    }))
    .sort((a, b) => b.calls - a.calls);
}

const REPORT_COLUMNS: { id: string; label: string; cell: (row: RunSummary) => string }[] = [
  { id: "call", label: "Call", cell: (row) => row.source_name || "" },
  { id: "agent", label: "Agent", cell: (row) => shownAgent(row.officer_name, row.officer_id) },
  { id: "campaign", label: "Campaign", cell: (row) => row.campaign || "" },
  { id: "team", label: "Team", cell: (row) => row.team || "" },
  { id: "product", label: "Product", cell: (row) => row.product || "" },
  { id: "sentiment", label: "Sentiment", cell: (row) => row.sentiment || "" },
  { id: "score", label: "Score", cell: (row) => (row.ai_overall == null ? "" : String(row.ai_overall)) },
  { id: "satisfaction", label: "Satisfaction", cell: (row) => row.csat || "" },
  { id: "resolved", label: "Resolved", cell: (row) => row.fcr || "" },
  { id: "coaching", label: "Coaching", cell: (row) => row.coaching || "" },
  {
    id: "when",
    label: "When",
    cell: (row) => {
      const shown = formatWhen(row.updated_at || row.created_at);
      return shown === "—" ? "" : shown;
    },
  },
];

function learningPlans(rows: RunSummary[]) {
  const byAgent = new Map<string, RunSummary[]>();
  for (const row of rows) {
    const name = shownAgent(row.officer_name, row.officer_id);
    const label = name === "—" ? "No agent tagged" : name;
    const list = byAgent.get(label) || [];
    list.push(row);
    byAgent.set(label, list);
  }
  const plans: { agent: string; text: string }[] = [];
  for (const [agent, calls] of byAgent) {
    const gaps = new Map<string, number>();
    for (const row of calls) {
      const seen = new Set<string>();
      for (const item of row.ai_highlights?.negative || []) {
        const gap = (item.name || "").trim();
        const key = gap.toLowerCase();
        if (!gap || seen.has(key)) continue;
        seen.add(key);
        gaps.set(gap, (gaps.get(gap) || 0) + 1);
      }
    }
    const repeated = [...gaps.entries()].filter(([, count]) => count >= 2).sort((a, b) => b[1] - a[1]);
    if (!repeated.length) continue;
    const latest = [...calls].sort((a, b) =>
      String(b.updated_at || b.created_at || "").localeCompare(String(a.updated_at || a.created_at || ""))
    );
    const note = (latest.find((row) => (row.coaching || "").trim())?.coaching || "").trim();
    const practice = repeated
      .slice(0, 3)
      .map(([gap, count]) => `${gap} (${count} calls)`)
      .join(", ");
    const text = note
      ? `Practice ${practice}. Latest note: ${note.length > 160 ? `${note.slice(0, 157).trimEnd()}…` : note}`
      : `Practice ${practice}.`;
    plans.push({ agent, text });
  }
  return plans.sort((a, b) => a.agent.localeCompare(b.agent));
}

function RollupTable({
  label,
  rows,
}: {
  label: string;
  rows: { name: string; calls: number; escalations: number; frustration: number; thanks: number; phrases: string[] }[];
}) {
  if (!rows.length) return <p className="muted">No scored calls in this view.</p>;
  return (
    <table className="rollup-table">
      <colgroup>
        <col className="rollup-name" />
        <col className="rollup-count" />
        <col className="rollup-count" />
        <col className="rollup-count" />
        <col className="rollup-count" />
        <col className="rollup-phrases" />
      </colgroup>
      <thead>
        <tr>
          <th>{label}</th>
          <th>Calls</th>
          <th>Escalations</th>
          <th>Frustration</th>
          <th>Thanks</th>
          <th>Phrases</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.name}>
            <td>{row.name}</td>
            <td>{row.calls}</td>
            <td>{row.escalations}</td>
            <td>{row.frustration}</td>
            <td>{row.thanks}</td>
            <td>{row.phrases.length ? row.phrases.join(", ") : "—"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function agentRollups(rows: RunSummary[]) {
  return rollupRows(rows, (row) => {
    const name = shownAgent(row.officer_name, row.officer_id);
    return name === "—" ? "No agent tagged" : name;
  });
}

function recurringIssues(rows: RunSummary[]) {
  const counts = new Map<string, { label: string; count: number }>();
  for (const row of rows) {
    const raw = (row.issue || row.call_nature || "").trim();
    if (raw.length < 4) continue;
    const key = raw.toLowerCase().replace(/\s+/g, " ");
    const current = counts.get(key) || { label: raw, count: 0 };
    current.count += 1;
    counts.set(key, current);
  }
  return [...counts.values()]
    .filter((item) => item.count >= 2)
    .sort((a, b) => b.count - a.count);
}

function shownLabel(value?: string | null): string {
  const text = (value || "").trim();
  if (!text || text.toLowerCase() === "unclear") return "—";
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function shownProduct(r: RunSummary): string {
  const product = shownLabel(r.product);
  if (product !== "—" && product.toLowerCase() !== "other") return product;
  return shownLabel(r.call_nature);
}

const SATISFACTION_SCALE = [
  { key: "high", name: "High", color: "#2a78d6" },
  { key: "neutral", name: "Neutral", color: "#283044" },
  { key: "low", name: "Low", color: "#64708a" },
  { key: "unclear", name: "Not clear", color: "#d41f1c" },
] as const;

const PRODUCT_CHOICES = ["debit card", "credit card", "loan", "account", "other"];

const SENTIMENT_SCALE = [
  { key: "pleasant", name: "Pleasant", color: "#2a78d6" },
  { key: "neutral", name: "Neutral", color: "#283044" },
  { key: "unpleasant", name: "Unpleasant", color: "#d41f1c" },
] as const;

function fixedSlices(
  rows: RunSummary[],
  pick: (row: RunSummary) => string | null | undefined,
  scale: readonly { key: string; name: string; color: string }[]
): { name: string; value: number; color: string }[] {
  const counts = new Map(scale.map((item) => [item.key, 0]));
  for (const row of rows) {
    const raw = (pick(row) || "").trim().toLowerCase();
    if (!counts.has(raw)) continue;
    counts.set(raw, (counts.get(raw) || 0) + 1);
  }
  return scale.map((item) => ({
    name: item.name,
    value: counts.get(item.key) || 0,
    color: item.color,
  }));
}

function shownResolved(value?: string | null): string {
  const text = (value || "").trim().toLowerCase();
  if (text === "yes") return "Yes";
  if (text === "no") return "No";
  return "—";
}

function defaultDirFor(col: RecentSortKey): "asc" | "desc" {
  return col === "when" || col === "score" ? "desc" : "asc";
}

function recentSortValue(r: RunSummary, key: RecentSortKey): string | number {
  switch (key) {
    case "call":
      return (r.call_id || r.source_name || "").toLowerCase();
    case "agent":
      return shownAgent(r.officer_name, r.officer_id) === "—"
        ? ""
        : shownAgent(r.officer_name, r.officer_id).toLowerCase();
    case "product":
      return (shownProduct(r) === "—" ? "" : shownProduct(r)).toLowerCase();
    case "sentiment":
      return (r.sentiment || "").toLowerCase();
    case "score":
      return r.ai_overall ?? -Infinity;
    case "satisfaction":
      return (r.csat || "").toLowerCase();
    case "resolved":
      return (r.fcr || "").toLowerCase();
    case "when":
      return Date.parse(r.updated_at || r.created_at || "") || 0;
    default:
      return 0;
  }
}

function compareSortValues(av: string | number, bv: string | number, dir: "asc" | "desc") {
  const mult = dir === "asc" ? 1 : -1;
  if (typeof av === "number" && typeof bv === "number") {
    if (av === bv) return 0;
    return av < bv ? -1 * mult : 1 * mult;
  }
  return String(av).localeCompare(String(bv), undefined, { sensitivity: "base" }) * mult;
}

function sortRecentRows(rows: RunSummary[], levels: SortLevel[]): RunSummary[] {
  if (!levels.length) return [...rows];
  return [...rows].sort((a, b) => {
    for (const { key, dir } of levels) {
      const cmp = compareSortValues(recentSortValue(a, key), recentSortValue(b, key), dir);
      if (cmp !== 0) return cmp;
    }
    return 0;
  });
}

/** Local YYYY-MM-DD for date inputs / day bounds. */
function toDateInputValue(iso?: string): string {
  if (!iso) return "";
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return "";
  const d = new Date(t);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function dayStartMs(yyyyMmDd: string): number {
  const [y, m, d] = yyyyMmDd.split("-").map(Number);
  return new Date(y, m - 1, d, 0, 0, 0, 0).getTime();
}

function dayEndMs(yyyyMmDd: string): number {
  const [y, m, d] = yyyyMmDd.split("-").map(Number);
  return new Date(y, m - 1, d, 23, 59, 59, 999).getTime();
}

function filterByWhenDate(
  rows: RunSummary[],
  from: string,
  to: string
): RunSummary[] {
  if (!from && !to) return rows;
  const start = from ? dayStartMs(from) : -Infinity;
  const end = to ? dayEndMs(to) : Infinity;
  return rows.filter((r) => {
    const t = Date.parse(r.updated_at || r.created_at || "");
    if (!Number.isFinite(t)) return false;
    return t >= start && t <= end;
  });
}

function SortTh({
  label,
  col,
  level,
  priority,
  multiActive,
  onToggle,
  onFlipDir,
}: {
  label: string;
  col: RecentSortKey;
  level?: SortLevel;
  priority?: number;
  multiActive?: boolean;
  onToggle: (col: RecentSortKey, multi?: boolean) => void;
  onFlipDir: (col: RecentSortKey) => void;
}) {
  const active = !!level;
  return (
    <th>
      <div className={`sort-th-wrap${active ? " active" : ""}`}>
        <button
          type="button"
          className={`sort-th${active ? " active" : ""}`}
          onClick={(e) => onToggle(col, e.shiftKey)}
          aria-label={active ? `Clear sort by ${label}` : `Sort by ${label}`}
          title={
            active
              ? "Click to clear · Shift+click another column to add"
              : "Click to sort · Shift+click to add"
          }
        >
          <span>{label}</span>
          {active && multiActive && priority != null ? (
            <span className="sort-priority" aria-hidden>
              {priority}
            </span>
          ) : null}
        </button>
        {active ? (
          <button
            type="button"
            className="sort-dir-btn"
            onClick={(e) => {
              e.stopPropagation();
              onFlipDir(col);
            }}
            aria-label={`Toggle ${label} sort direction`}
            title="Toggle direction"
          >
            {level!.dir === "asc" ? "↑" : "↓"}
          </button>
        ) : (
          <span className="sort-indicator" aria-hidden>
            ↕
          </span>
        )}
      </div>
    </th>
  );
}

function RecentTable({
  rows,
  selectedId,
  onOpenRun,
  onDeleteRun,
  canDelete = true,
}: {
  rows: RunSummary[];
  selectedId: string | null;
  onOpenRun: (id: string) => void;
  onDeleteRun: (id: string, label?: string) => void;
  canDelete?: boolean;
}) {
  const [sortLevels, setSortLevels] = useState<SortLevel[]>(DEFAULT_SORT);
  const [page, setPage] = useState(1);
  const [pageDraft, setPageDraft] = useState("1");
  const [pageSize, setPageSize] = useState(DEFAULT_PAGE_SIZE);
  const [pageSizeDraft, setPageSizeDraft] = useState(String(DEFAULT_PAGE_SIZE));
  const [whenFrom, setWhenFrom] = useState("");
  const [whenTo, setWhenTo] = useState("");
  const [whenOpen, setWhenOpen] = useState(false);
  const whenFilterRef = useRef<HTMLTableCellElement>(null);

  function applyPageSize(raw: string) {
    const n = Number.parseInt(raw, 10);
    if (!Number.isFinite(n)) {
      setPageSizeDraft(String(pageSize));
      return;
    }
    const next = Math.min(MAX_PAGE_SIZE, Math.max(MIN_PAGE_SIZE, n));
    setPageSize(next);
    setPageSizeDraft(String(next));
    setPage(1);
  }

  function applyPageJump(raw: string, total: number) {
    const n = Number.parseInt(raw, 10);
    if (!Number.isFinite(n)) {
      setPageDraft(String(page));
      return;
    }
    const next = Math.min(Math.max(1, total), Math.max(1, n));
    setPage(next);
    setPageDraft(String(next));
  }

  useEffect(() => {
    if (!whenOpen) return;
    function onDoc(e: globalThis.MouseEvent) {
      if (!whenFilterRef.current?.contains(e.target as Node)) setWhenOpen(false);
    }
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, [whenOpen]);

  function onToggleSort(col: RecentSortKey, multi = false) {
    setSortLevels((cur) => {
      const existing = cur.find((s) => s.key === col);
      if (existing) {
        // Same column again clears it (or drops from multi stack).
        return cur.filter((s) => s.key !== col);
      }
      if (multi) return [...cur, { key: col, dir: defaultDirFor(col) }];
      // Default: single-column sort.
      return [{ key: col, dir: defaultDirFor(col) }];
    });
    setPage(1);
  }

  function onFlipDir(col: RecentSortKey) {
    setSortLevels((cur) =>
      cur.map((s) =>
        s.key === col ? { ...s, dir: s.dir === "asc" ? "desc" : "asc" } : s
      )
    );
    setPage(1);
  }

  function clearSort() {
    setSortLevels([]);
    setPage(1);
  }

  function clearWhenFilter() {
    setWhenFrom("");
    setWhenTo("");
    setPage(1);
  }

  const filtered = filterByWhenDate(rows, whenFrom, whenTo);
  const sorted = sortRecentRows(filtered, sortLevels);
  const totalPages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const start = (safePage - 1) * pageSize;
  const pageRows = sorted.slice(start, start + pageSize);
  const from = sorted.length === 0 ? 0 : start + 1;
  const to = Math.min(start + pageSize, sorted.length);
  const whenFiltered = !!(whenFrom || whenTo);
  const sortActive = sortLevels.length > 0;

  useEffect(() => {
    if (page !== safePage) setPage(safePage);
  }, [page, safePage]);

  useEffect(() => {
    setPageDraft(String(safePage));
  }, [safePage]);

  function levelFor(col: RecentSortKey) {
    return sortLevels.find((s) => s.key === col);
  }

  function priorityFor(col: RecentSortKey) {
    const i = sortLevels.findIndex((s) => s.key === col);
    return i >= 0 ? i + 1 : undefined;
  }

  return (
    <>
      <div className="recent-toolbar">
        <span className="recent-toolbar-hint">
          {sortActive
            ? sortLevels.length > 1
              ? `Sort: ${sortLevels.map((s, i) => `${i + 1}.${s.key} ${s.dir === "asc" ? "↑" : "↓"}`).join(" · ")}`
              : `Sorted by ${sortLevels[0].key} ${sortLevels[0].dir === "asc" ? "↑" : "↓"}`
            : "Click a column to sort"}
        </span>
        <div className="recent-toolbar-actions">
          {whenFiltered ? (
            <button type="button" className="linkish" onClick={clearWhenFilter}>
              Clear dates
            </button>
          ) : null}
          {sortActive ? (
            <button type="button" className="linkish" onClick={clearSort}>
              Clear sort
            </button>
          ) : null}
        </div>
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <SortTh
                label="Call"
                col="call"
                level={levelFor("call")}
                priority={priorityFor("call")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Agent"
                col="agent"
                level={levelFor("agent")}
                priority={priorityFor("agent")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Product"
                col="product"
                level={levelFor("product")}
                priority={priorityFor("product")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Sentiment"
                col="sentiment"
                level={levelFor("sentiment")}
                priority={priorityFor("sentiment")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Score"
                col="score"
                level={levelFor("score")}
                priority={priorityFor("score")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Satisfaction"
                col="satisfaction"
                level={levelFor("satisfaction")}
                priority={priorityFor("satisfaction")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Resolved"
                col="resolved"
                level={levelFor("resolved")}
                priority={priorityFor("resolved")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <th ref={whenFilterRef} className="when-th">
                <div className={`sort-th-wrap${levelFor("when") ? " active" : ""}`}>
                  <button
                    type="button"
                    className={`sort-th${levelFor("when") ? " active" : ""}`}
                    onClick={(e) => onToggleSort("when", e.shiftKey)}
                    aria-label={
                      levelFor("when") ? "Clear sort by When" : "Sort by When"
                    }
                    title={
                      levelFor("when")
                        ? "Click to clear · Shift+click another column to add"
                        : "Click to sort · Shift+click to add"
                    }
                  >
                    <span>When</span>
                    {sortLevels.length > 1 && priorityFor("when") != null ? (
                      <span className="sort-priority" aria-hidden>
                        {priorityFor("when")}
                      </span>
                    ) : null}
                  </button>
                  {levelFor("when") ? (
                    <button
                      type="button"
                      className="sort-dir-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        onFlipDir("when");
                      }}
                      aria-label="Toggle When sort direction"
                      title="Toggle direction"
                    >
                      {levelFor("when")!.dir === "asc" ? "↑" : "↓"}
                    </button>
                  ) : (
                    <span className="sort-indicator" aria-hidden>
                      ↕
                    </span>
                  )}
                  <button
                    type="button"
                    className={`when-cal-btn${whenFiltered ? " active" : ""}${whenOpen ? " open" : ""}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      setWhenOpen((v) => !v);
                    }}
                    aria-expanded={whenOpen}
                    aria-label="Filter by date"
                    title="Filter by date"
                  >
                    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden>
                      <rect
                        x="2"
                        y="3"
                        width="12"
                        height="11"
                        rx="1.5"
                        stroke="currentColor"
                        strokeWidth="1.4"
                      />
                      <path
                        d="M2 6.5h12M5 1.5v3M11 1.5v3"
                        stroke="currentColor"
                        strokeWidth="1.4"
                        strokeLinecap="round"
                      />
                    </svg>
                  </button>
                </div>
                {whenOpen ? (
                  <div className="when-cal-pop" role="dialog" aria-label="When date filter">
                    <label className="when-cal-field">
                      <span>From</span>
                      <input
                        type="date"
                        value={whenFrom}
                        max={whenTo || undefined}
                        onChange={(e) => {
                          setWhenFrom(e.target.value);
                          setPage(1);
                        }}
                      />
                    </label>
                    <label className="when-cal-field">
                      <span>To</span>
                      <input
                        type="date"
                        value={whenTo}
                        min={whenFrom || undefined}
                        onChange={(e) => {
                          setWhenTo(e.target.value);
                          setPage(1);
                        }}
                      />
                    </label>
                    <div className="when-cal-actions">
                      <button
                        type="button"
                        className="linkish"
                        onClick={() => {
                          const today = toDateInputValue(new Date().toISOString());
                          setWhenFrom(today);
                          setWhenTo(today);
                          setPage(1);
                        }}
                      >
                        Today
                      </button>
                      <button type="button" className="linkish" onClick={clearWhenFilter}>
                        Clear
                      </button>
                    </div>
                  </div>
                ) : null}
              </th>
              {canDelete ? <th aria-label="Actions" /> : null}
            </tr>
          </thead>
          <tbody>
            {pageRows.length === 0 ? (
              <tr className="empty-row">
                <td colSpan={canDelete ? 9 : 8}>
                  <p className="empty">No rows match the current filters.</p>
                </td>
              </tr>
            ) : (
              pageRows.map((r: RunSummary) => {
                return (
                  <tr
                    key={r.id}
                    className={r.id === selectedId ? "active" : undefined}
                    onClick={() => onOpenRun(r.id)}
                  >
                    <td>
                      <strong>{(r.source_name || r.call_id || "").replace(/\.(mp3|wav|m4a)$/i, "")}</strong>
                    </td>
                    <td>{shownAgent(r.officer_name, r.officer_id)}</td>
                    <td>{shownProduct(r)}</td>
                    <td>{shownLabel(r.sentiment)}</td>
                    <td className="ai-score-cell">
                      <AiScoreHover score={r.ai_overall} highlights={r.ai_highlights} />
                    </td>
                    <td>{shownLabel(r.csat)}</td>
                    <td>{shownResolved(r.fcr)}</td>
                    <td className="muted-cell">
                      {formatWhen(r.updated_at || r.created_at)}
                    </td>
                    {canDelete ? (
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
                    ) : null}
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
      <div className="table-pager">
        <span className="table-pager-meta">
          {from}–{to} of {sorted.length}
          {whenFiltered ? ` · filtered from ${rows.length}` : ""}
        </span>
        <div className="table-pager-actions">
          <label className="table-pager-size">
            <span>Per page</span>
            <input
              type="number"
              className="table-pager-size-input"
              min={MIN_PAGE_SIZE}
              max={MAX_PAGE_SIZE}
              step={1}
              value={pageSizeDraft}
              onChange={(e) => setPageSizeDraft(e.target.value)}
              onBlur={() => applyPageSize(pageSizeDraft)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.currentTarget.blur();
                }
              }}
              aria-label="Sessions per page"
            />
          </label>
          <button
            type="button"
            className="btn-secondary table-pager-btn"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
          >
            Prev
          </button>
          <label className="table-pager-page">
            <input
              type="number"
              className="table-pager-page-input"
              min={1}
              max={totalPages}
              step={1}
              value={pageDraft}
              onChange={(e) => setPageDraft(e.target.value)}
              onBlur={() => applyPageJump(pageDraft, totalPages)}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.currentTarget.blur();
              }}
              aria-label="Go to page"
            />
            <span>/ {totalPages}</span>
          </label>
          <button
            type="button"
            className="btn-secondary table-pager-btn"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
          >
            Next
          </button>
        </div>
      </div>
    </>
  );
}

type Props = {
  data: Dash | null;
  error: string | null;
  onRetry?: () => void;
  onOpenRun: (id: string) => void;
  onDeleteRun: (id: string, label?: string) => void;
  onEvaluate?: () => void;
  canDelete?: boolean;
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
    <div
      className="kpi reveal"
      style={{ ["--reveal-delay" as string]: `${delay}ms` }}
    >
      <div className={`kpi-icon ${tone}`}>{icon}</div>
      <span className="kpi-label">{label}</span>
      <strong className="kpi-value num">
        <AnimatedNumber value={value} suffix={suffix} decimals={decimals} />
      </strong>
      {hint ? <em className="kpi-hint">{hint}</em> : null}
    </div>
  );
}

function concisePoint(item: AiHighlightItem) {
  const note = (item.note || "").trim();
  const first = note ? note.split(/(?<=[.!?])\s+/)[0] || note : "";
  const body = first || item.name;
  const clipped = body.length > 90 ? body.slice(0, 87).trimEnd() + "…" : body;
  // Prefer bold param heading + short reason when we have a note.
  if (first && item.name && !first.toLowerCase().includes(item.name.toLowerCase().slice(0, 12))) {
    const reason = clipped.length > 90 ? clipped.slice(0, 87).trimEnd() + "…" : clipped;
    return (
      <>
        <strong>{item.name}</strong>
        {" — "}
        {reason}
      </>
    );
  }
  if (item.name && clipped === item.name) {
    return <strong>{item.name}</strong>;
  }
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

function HighlightList({
  title,
  tone,
  items,
}: {
  title: string;
  tone: "pos" | "neg";
  items: AiHighlightItem[];
}) {
  if (!items.length) return null;
  return (
    <div className={`ai-hover-block ai-hover-${tone}`}>
      <div className="ai-hover-section-title">{title}</div>
      <ul className="ai-hover-list">
        {items.map((item) => (
          <li key={`${tone}-${item.name}`}>{concisePoint(item)}</li>
        ))}
      </ul>
    </div>
  );
}

function AiScoreHover({
  score,
  highlights,
}: {
  score: number | null | undefined;
  highlights?: AiHighlights | null;
}) {
  const positive = highlights?.positive || [];
  const negative = highlights?.negative || [];
  const hasCard = !!(positive.length || negative.length);
  const [cardStyle, setCardStyle] = useState<CSSProperties | null>(null);
  const hideTimer = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (hideTimer.current != null) window.clearTimeout(hideTimer.current);
    };
  }, []);

  function clearHide() {
    if (hideTimer.current != null) {
      window.clearTimeout(hideTimer.current);
      hideTimer.current = null;
    }
  }

  function showCard(el: HTMLElement) {
    if (!hasCard) return;
    clearHide();
    const r = el.getBoundingClientRect();
    const width = 320;
    const gap = 8;
    const pad = 12;
    const left = Math.max(pad, Math.min(r.left, window.innerWidth - width - pad));
    const spaceBelow = window.innerHeight - r.bottom - gap - pad;
    const spaceAbove = r.top - gap - pad;
    const preferredMax = Math.min(360, Math.floor(window.innerHeight * 0.7));
    // Prefer the side with enough room; near table bottom this flips upward.
    const placeAbove =
      spaceBelow < preferredMax && spaceAbove >= spaceBelow;
    const available = Math.max(140, placeAbove ? spaceAbove : spaceBelow);
    const maxHeight = Math.min(preferredMax, available);
    setCardStyle({
      position: "fixed",
      top: placeAbove ? Math.max(pad, r.top - gap) : r.bottom + gap,
      left,
      width,
      maxHeight,
      transform: placeAbove ? "translateY(-100%)" : undefined,
      zIndex: 80,
    });
  }

  function scheduleHide() {
    clearHide();
    hideTimer.current = window.setTimeout(() => setCardStyle(null), 160);
  }

  return (
    <span
      className={hasCard ? "ai-score-hover has-card" : "ai-score-hover"}
      onClick={(e) => e.stopPropagation()}
      onMouseEnter={(e) => showCard(e.currentTarget)}
      onMouseLeave={scheduleHide}
      onFocus={(e) => showCard(e.currentTarget)}
      onBlur={scheduleHide}
      tabIndex={hasCard ? 0 : undefined}
    >
      <span className="ai-score-value mono">{score ?? "—"}</span>
      {hasCard && cardStyle
        ? createPortal(
            <span
              className="ai-hover-card"
              role="tooltip"
              style={cardStyle}
              onMouseEnter={clearHide}
              onMouseLeave={scheduleHide}
              onClick={(e) => e.stopPropagation()}
            >
              <HighlightList title="Positive" tone="pos" items={positive} />
              <HighlightList title="Negative" tone="neg" items={negative} />
            </span>,
            document.body
          )
        : null}
    </span>
  );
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

type FieldDot = {
  bx: number;
  by: number;
  z: number;
  accent: boolean;
};

function MisHeroBanner({
  avgAi,
  sampleCount,
  onEvaluate,
}: {
  avgAi: number;
  sampleCount: number;
  onEvaluate?: () => void;
}) {
  const rootRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rafRef = useRef<number | null>(null);
  const targetRef = useRef({ x: 0.72, y: 0.42, active: false });
  const currentRef = useRef({ x: 0.72, y: 0.42, active: 0 });
  const dotsRef = useRef<FieldDot[]>([]);
  const sizeRef = useRef({ w: 0, h: 0, dpr: 1 });

  useEffect(() => {
    const reduce =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const canvas = canvasRef.current;
    const root = rootRef.current;
    if (!canvas || !root) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Depth field denser on the stage (right); quieter under copy.
    const dots: FieldDot[] = [];
    for (let i = 0; i < 96; i++) {
      const t = i / 96;
      const rightBias = 0.38 + Math.pow(Math.random(), 0.55) * 0.62;
      dots.push({
        bx: rightBias * 0.92 + (Math.random() - 0.5) * 0.08,
        by: 0.08 + Math.random() * 0.84,
        z: 0.12 + Math.random() * 0.88,
        accent: t > 0.88 && Math.random() > 0.55,
      });
    }
    dotsRef.current = dots;

    const resize = () => {
      const r = root.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      sizeRef.current = { w: r.width, h: r.height, dpr };
      canvas.width = Math.max(1, Math.floor(r.width * dpr));
      canvas.height = Math.max(1, Math.floor(r.height * dpr));
      canvas.style.width = `${r.width}px`;
      canvas.style.height = `${r.height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(root);

    if (reduce) {
      const { w, h } = sizeRef.current;
      ctx.clearRect(0, 0, w, h);
      for (const d of dots) {
        const r = 0.7 + d.z * 1.6;
        ctx.beginPath();
        ctx.fillStyle = d.accent
          ? `rgba(238, 39, 34, ${0.2 + d.z * 0.35})`
          : `rgba(255, 255, 255, ${0.08 + d.z * 0.28})`;
        ctx.arc(d.bx * w, d.by * h, r, 0, Math.PI * 2);
        ctx.fill();
      }
      return () => ro.disconnect();
    }

    const started = performance.now();
    // Enter/leave: slow active blend so direction never snaps.
    const ENTER_ACTIVE_K = 0.045;
    const LEAVE_ACTIVE_K = 0.035; // ~1.2–1.5s fade
    const HOVER_TRACK_K = 0.08; // gentle cursor follow (not twitchy)

    const tick = (now: number) => {
      const t = targetRef.current;
      const c = currentRef.current;
      if (t.active) {
        c.x += (t.x - c.x) * HOVER_TRACK_K;
        c.y += (t.y - c.y) * HOVER_TRACK_K;
        c.active += (1 - c.active) * ENTER_ACTIVE_K;
      } else {
        // Fade hover weight only — keep last look; no yank back to a rest point.
        c.active += (0 - c.active) * LEAVE_ACTIVE_K;
      }
      root.style.setProperty("--spot", c.active.toFixed(3));

      const { w, h } = sizeRef.current;
      if (w < 1 || h < 1) {
        rafRef.current = window.requestAnimationFrame(tick);
        return;
      }

      // Idle sway — closer to hover so the hero always feels alive.
      const elapsed = now - started;
      const idlePx = Math.sin(elapsed * 0.00034) * 0.72;
      const idlePy = Math.cos(elapsed * 0.00027) * 0.58;
      const idlePx2 = Math.sin(elapsed * 0.0002 + 1.1) * 0.32;
      const idlePy2 = Math.cos(elapsed * 0.00022 + 0.7) * 0.26;

      const mx = c.x * w;
      const my = c.y * h;
      const cursorPx = (c.x - 0.5) * 2;
      const cursorPy = (c.y - 0.5) * 2;
      // Smoothstep: soft ramp at enter/leave so parallax doesn’t flip abruptly.
      const hover = c.active * c.active * (3 - 2 * c.active);

      ctx.clearRect(0, 0, w, h);

      for (const d of dotsRef.current) {
        const depth = d.z;
        // Idle ~45–55% of hover travel — alive, still quieter than pointer.
        const idleShift = 16 + depth * 28;
        const hoverShift = 28 + depth * 48;

        let x =
          d.bx * w -
          (idlePx + idlePx2) * idleShift * depth -
          cursorPx * hoverShift * depth * hover;
        let y =
          d.by * h -
          (idlePy + idlePy2) * idleShift * depth -
          cursorPy * hoverShift * depth * hover;

        const dist = Math.hypot(x - mx, y - my);
        const influence = hover * Math.max(0, 1 - dist / 170);
        if (influence > 0) {
          x += (mx - x) * influence * 0.08 * depth;
          y += (my - y) * influence * 0.08 * depth;
        }

        const r = 0.55 + depth * 2.05 + influence * 1.1;
        const a =
          (0.11 + depth * 0.4 + influence * 0.45) * (0.78 + hover * 0.28);

        ctx.beginPath();
        ctx.fillStyle = d.accent
          ? `rgba(238, 39, 34, ${(0.2 + depth * 0.38 + influence * 0.32).toFixed(3)})`
          : `rgba(230, 238, 255, ${a.toFixed(3)})`;
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }

      rafRef.current = window.requestAnimationFrame(tick);
    };

    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      ro.disconnect();
      if (rafRef.current != null) window.cancelAnimationFrame(rafRef.current);
    };
  }, []);

  function onMove(e: MouseEvent<HTMLElement>) {
    const el = rootRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return;
    targetRef.current = {
      x: (e.clientX - r.left) / r.width,
      y: (e.clientY - r.top) / r.height,
      active: true,
    };
  }

  function onLeave() {
    targetRef.current = { ...targetRef.current, active: false };
  }

  return (
    <section
      ref={rootRef}
      className="mis-hero reveal"
      style={{ ["--reveal-delay" as string]: "0ms", ["--spot" as string]: "0" } as CSSProperties}
      onMouseMove={onMove}
      onMouseLeave={onLeave}
    >
      <div className="mis-hero-stage" aria-hidden>
        <div className="mis-hero-glow mis-hero-glow-a" />
        <div className="mis-hero-glow mis-hero-glow-b" />
        <div className="mis-hero-grid" />
        <canvas ref={canvasRef} className="mis-hero-field" />
        <div className="mis-hero-proof">
          <p className="mis-hero-proof-kicker">
            {sampleCount > 0
              ? `Avg score · ${sampleCount} call${sampleCount === 1 ? "" : "s"}`
              : "Avg score"}
          </p>
          <div className="mis-hero-proof-row mis-hero-proof-ai">
            <em>AI quality score</em>
            <strong className="num">
              <AnimatedNumber value={Math.round(avgAi)} />
              <span className="mis-hero-proof-unit">/100</span>
            </strong>
          </div>
          <p className="mis-hero-proof-caption">
            Mean quality score across scored calls.
          </p>
        </div>
      </div>
      <div className="mis-hero-copy">
        <div className="mis-hero-brand">
          <img
            className="mis-hero-mark"
            src={withBase("/brand/bank-alfalah-mark.svg")}
            alt="Bank Alfalah"
            width={48}
            height={48}
            decoding="async"
          />
          <span className="mis-hero-product">QOC</span>
        </div>
        <h1 className="mis-hero-title">Quality evaluation you can trust</h1>
        <p className="mis-hero-sub">
          AI scores Urdu contact-centre calls and prepares the findings for review.
        </p>
        {onEvaluate ? (
          <div className="mis-hero-actions">
            <button type="button" className="run mis-hero-cta" onClick={onEvaluate}>
              Evaluate a call
            </button>
          </div>
        ) : null}
      </div>
    </section>
  );
}

function FilterMenu({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: { value: string; label: string }[];
  onChange: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const current = options.find((option) => option.value === value)?.label || label;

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
    <div
      className={`filter-menu${open ? " open" : ""}${value !== options[0]?.value ? " active" : ""}`}
      ref={rootRef}
    >
      <button
        type="button"
        className="filter-menu-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={label}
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
        <ul className="filter-menu-list" role="listbox" aria-label={label}>
          {options.map((option) => (
            <li key={option.value}>
              <button
                type="button"
                role="option"
                aria-selected={option.value === value}
                className={option.value === value ? "active" : undefined}
                onClick={() => {
                  onChange(option.value);
                  setOpen(false);
                }}
              >
                {option.label}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function dailyTrend(rows: RunSummary[]) {
  const buckets = new Map<string, { sum: number; n: number }>();
  const ordered = [...rows]
    .filter((row) => row.ai_overall != null && row.updated_at)
    .sort((a, b) => String(a.updated_at).localeCompare(String(b.updated_at)));
  for (const row of ordered) {
    const day = String(row.updated_at).slice(0, 10);
    const bucket = buckets.get(day) || { sum: 0, n: 0 };
    bucket.sum += Number(row.ai_overall);
    bucket.n += 1;
    buckets.set(day, bucket);
  }
  return [...buckets.entries()].map(([day, bucket]) => ({
    name: day.slice(5),
    fullName: day,
    qacc: 0,
    ai: Math.round((bucket.sum / bucket.n) * 10) / 10,
  }));
}

export default function Dashboard({
  data,
  error,
  onRetry,
  onOpenRun,
  onDeleteRun,
  onEvaluate,
  canDelete = true,
  selectedId,
}: Props) {
  const [query, setQuery] = useState("");
  const [productFilter, setProductFilter] = useState("all");
  const [sentimentFilter, setSentimentFilter] = useState("all");
  const [agentFilter, setAgentFilter] = useState("all");
  const [campaignFilter, setCampaignFilter] = useState("all");
  const [teamFilter, setTeamFilter] = useState("all");
  const [fromDate, setFromDate] = useState("");
  const [toDate, setToDate] = useState("");
  const [roster, setRoster] = useState<string[]>([]);
  const [campaignNames, setCampaignNames] = useState<string[]>([]);
  const [teamNames, setTeamNames] = useState<string[]>([]);
  const [hitIds, setHitIds] = useState<string[] | null>(null);
  const [exportOpen, setExportOpen] = useState(false);
  const [exportCols, setExportCols] = useState<string[]>(() => REPORT_COLUMNS.map((column) => column.id));
  const exportRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    apiFetch("/api/agents")
      .then((res) => (res.ok ? res.json() : { agents: [] }))
      .then((body) => {
        setRoster(
          Array.isArray(body.agents)
            ? body.agents.map((agent: { name?: string }) => String(agent.name || "").trim()).filter(Boolean)
            : []
        );
        setCampaignNames(Array.isArray(body.campaigns) ? body.campaigns.map(String) : []);
        setTeamNames(Array.isArray(body.teams) ? body.teams.map(String) : []);
      })
      .catch(() => {
        setRoster([]);
        setCampaignNames([]);
        setTeamNames([]);
      });
  }, []);

  useEffect(() => {
    if (!exportOpen) return;
    const onPointer = (event: globalThis.MouseEvent) => {
      if (!exportRef.current?.contains(event.target as Node)) setExportOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setExportOpen(false);
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [exportOpen]);

  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      setHitIds(null);
      return;
    }
    const handle = window.setTimeout(() => {
      apiFetch(`/api/search?q=${encodeURIComponent(q)}`)
        .then((res) => res.json())
        .then((body) => setHitIds(Array.isArray(body.ids) ? body.ids : []))
        .catch(() => setHitIds([]));
    }, 250);
    return () => window.clearTimeout(handle);
  }, [query]);

  if (error) {
    return (
      <div className="insights">
        <section className="card empty-state reveal">
          <h2>Dashboard unavailable</h2>
          <p>{error}</p>
          {onRetry ? (
            <div className="empty-state-actions">
              <button type="button" className="run" onClick={onRetry}>
                Try again
              </button>
            </div>
          ) : null}
        </section>
      </div>
    );
  }
  if (!data) {
    return (
      <div className="insights">
        <div className="skeleton-hero mis-hero-skeleton" />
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
  const needle = query.trim().toLowerCase();
  const view = data.recent.filter((row) => {
    if (fromDate || toDate) {
      const when = Date.parse(row.updated_at || row.created_at || "");
      if (!Number.isFinite(when)) return false;
      if (fromDate && when < dayStartMs(fromDate)) return false;
      if (toDate && when > dayEndMs(toDate)) return false;
    }
    if (
      agentFilter !== "all" &&
      shownAgent(row.officer_name, row.officer_id).toLowerCase() !== agentFilter.toLowerCase()
    ) {
      return false;
    }
    if (
      campaignFilter !== "all" &&
      (row.campaign || "").trim().toLowerCase() !== campaignFilter.toLowerCase()
    ) {
      return false;
    }
    if (teamFilter !== "all" && (row.team || "").trim().toLowerCase() !== teamFilter.toLowerCase()) {
      return false;
    }
    if (productFilter !== "all" && (row.product || "").trim().toLowerCase() !== productFilter) return false;
    if (sentimentFilter !== "all" && (row.sentiment || "").toLowerCase() !== sentimentFilter) {
      return false;
    }
    if (needle.length >= 2) {
      if (hitIds) return hitIds.includes(row.id);
      const blob = [
        row.source_name,
        row.product,
        row.call_nature,
        row.coaching,
        row.notes,
        ...(row.keywords || []),
      ]
        .join(" ")
        .toLowerCase();
      if (!blob.includes(needle)) return false;
    }
    return true;
  });
  const productOptions = mergeOptionNames(
    PRODUCT_CHOICES,
    data.recent.map((row) => (row.product || "").trim())
  );
  const agentOptions = mergeOptionNames(
    roster,
    data.recent
      .map((row) => shownAgent(row.officer_name, row.officer_id))
      .filter((name) => name !== "—")
  );
  const productCounts = new Map<string, number>();
  for (const row of view) {
    const name = shownProduct(row);
    if (name === "—") continue;
    productCounts.set(name, (productCounts.get(name) || 0) + 1);
  }
  const catData = [...productCounts.entries()].map(([name, value]) => ({ name, value }));
  const satisfactionData = fixedSlices(view, (row) => row.csat, SATISFACTION_SCALE);
  const sentimentData = fixedSlices(view, (row) => row.sentiment, SENTIMENT_SCALE);
  const statusMix = data.status_mix || [];
  const trend = dailyTrend(view);
  const coachingRows = view.filter((row) => (row.coaching || "").trim());
  const plans = learningPlans(view);
  const moodRows = view.filter((row) => row.mood_drop);
  const coverage = data.agent_coverage;

  const scorePairs = data.score_pairs || [];
  const scoreSample =
    scorePairs.length > 0 ? scorePairs.length : trend.length > 0 ? trend.length : t.evaluated;
  const avgAi =
    scorePairs.length > 0
      ? scorePairs.reduce((s, p) => s + Number(p.ai_overall ?? 0), 0) / scorePairs.length
      : trend.length > 0
        ? trend.reduce((s, p) => s + p.ai, 0) / trend.length
        : 0;

  return (
    <div className="insights">
      <MisHeroBanner
        avgAi={avgAi}
        sampleCount={scoreSample}
        onEvaluate={onEvaluate}
      />

      <div className="kpi-grid">
        <Kpi label="Received" value={t.received} hint="Calls ingested" tone="blue" icon={I.inbox} delay={60} />
        <Kpi label="Evaluated" value={t.evaluated} hint="Scored by AI" tone="green" icon={I.check} delay={100} />
        <Kpi
          label="Unable"
          value={t.unable_to_evaluate}
          hint="Exceptions"
          tone="red"
          icon={I.alert}
          delay={140}
        />
        <Kpi
          label="Unpleasant"
          value={(data.sentiment_breakdown || []).find((x) => x.label.toLowerCase() === "unpleasant")?.count || 0}
          hint="Calls with a negative experience"
          tone="amber"
          icon={I.delta}
          delay={180}
        />
        <Kpi
          label="Satisfaction"
          value={(data.csat_breakdown || []).find((x) => x.label.toLowerCase() === "high")?.count || 0}
          hint="Calls with high satisfaction"
          tone="brand"
          icon={I.stamp}
          delay={220}
        />
        <Kpi
          label="Resolved"
          value={(data.fcr_breakdown || []).find((x) => x.label === "Yes")?.count || 0}
          hint="Resolved on the call"
          tone="neutral"
          icon={I.check}
          delay={260}
        />
      </div>

      <section
        className="card mis-ops reveal"
        style={{ ["--reveal-delay" as string]: "300ms" }}
      >
        <div className="card-head mis-ops-head">
          <div className="mis-ops-titles">
            <h2>Scoring time</h2>
            <span>After upload</span>
          </div>
        </div>
        <div className="tat-grid">
          <Kpi
            label="Average"
            value={tat?.avg_seconds != null ? tat.avg_seconds / 60 : 0}
            hint={tat?.avg_label || "No completed runs"}
            tone="blue"
            icon={I.clock}
            suffix=" min"
            decimals={1}
            delay={40}
          />
          <Kpi
            label="Median"
            value={tat?.median_seconds != null ? tat.median_seconds / 60 : 0}
            hint={tat?.median_label || "No completed runs"}
            tone="neutral"
            icon={I.clock}
            suffix=" min"
            decimals={1}
            delay={80}
          />
          <Kpi
            label="Resolved"
            value={
              (data.fcr_breakdown || []).reduce((sum, row) => sum + row.count, 0)
                ? (100 *
                    ((data.fcr_breakdown || []).find((row) => row.label === "Yes")?.count || 0)) /
                  (data.fcr_breakdown || []).reduce((sum, row) => sum + row.count, 0)
                : 0
            }
            hint="Share of calls resolved on the first contact"
            tone="green"
            icon={I.gauge}
            suffix="%"
            decimals={1}
            delay={120}
          />
        </div>
        {statusMix.length ? (
          <div className="status-mix">
            <p className="status-mix-label">Status mix</p>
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

      <div className="call-filters">
        <input
          value={query}
          placeholder="Search calls"
          aria-label="Search calls"
          onChange={(e) => setQuery(e.target.value)}
        />
        <input
          type="date"
          aria-label="From"
          value={fromDate}
          onChange={(e) => setFromDate(e.target.value)}
        />
        <input
          type="date"
          aria-label="To"
          value={toDate}
          min={fromDate || undefined}
          onChange={(e) => setToDate(e.target.value)}
        />
        <FilterMenu
          label="Agent"
          value={agentFilter}
          onChange={setAgentFilter}
          options={[
            { value: "all", label: "All agents" },
            ...agentOptions.map((name) => ({ value: name, label: name })),
          ]}
        />
        <FilterMenu
          label="Campaign"
          value={campaignFilter}
          onChange={setCampaignFilter}
          options={[
            { value: "all", label: "All campaigns" },
            ...mergeOptionNames(
              campaignNames,
              data.recent.map((row) => (row.campaign || "").trim())
            ).map((name) => ({ value: name, label: name })),
          ]}
        />
        <FilterMenu
          label="Team"
          value={teamFilter}
          onChange={setTeamFilter}
          options={[
            { value: "all", label: "All teams" },
            ...mergeOptionNames(
              teamNames,
              data.recent.map((row) => (row.team || "").trim())
            ).map((name) => ({ value: name, label: name })),
          ]}
        />
        <FilterMenu
          label="Product"
          value={productFilter}
          onChange={setProductFilter}
          options={[
            { value: "all", label: "All products" },
            ...productOptions.map((item) => ({
              value: item.toLowerCase(),
              label: item
                .split(" ")
                .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
                .join(" "),
            })),
          ]}
        />
        <FilterMenu
          label="Sentiment"
          value={sentimentFilter}
          onChange={setSentimentFilter}
          options={[
            { value: "all", label: "All sentiments" },
            { value: "pleasant", label: "Pleasant" },
            { value: "neutral", label: "Neutral" },
            { value: "unpleasant", label: "Unpleasant" },
          ]}
        />
        <button
          type="button"
          className="btn-secondary"
          disabled={
            !query.trim() &&
            !fromDate &&
            !toDate &&
            agentFilter === "all" &&
            campaignFilter === "all" &&
            teamFilter === "all" &&
            productFilter === "all" &&
            sentimentFilter === "all"
          }
          onClick={() => {
            setQuery("");
            setFromDate("");
            setToDate("");
            setAgentFilter("all");
            setCampaignFilter("all");
            setTeamFilter("all");
            setProductFilter("all");
            setSentimentFilter("all");
          }}
        >
          Clear filters
        </button>
        <div className="export-menu" ref={exportRef}>
          <button
            type="button"
            className="btn-secondary"
            aria-expanded={exportOpen}
            onClick={() => setExportOpen((open) => !open)}
          >
            Download report
          </button>
          {exportOpen ? (
            <div className="export-panel" role="dialog" aria-label="Choose columns">
              <p className="export-panel-title">Choose columns</p>
              {REPORT_COLUMNS.map((column) => (
                <label key={column.id} className="checkbox-field">
                  <span>
                    <input
                      type="checkbox"
                      checked={exportCols.includes(column.id)}
                      onChange={() =>
                        setExportCols((current) =>
                          current.includes(column.id)
                            ? current.filter((id) => id !== column.id)
                            : [...current, column.id]
                        )
                      }
                    />
                    {column.label}
                  </span>
                </label>
              ))}
              <button
                type="button"
                className="run"
                disabled={exportCols.length === 0}
                onClick={() => {
                  const chosen = REPORT_COLUMNS.filter((column) => exportCols.includes(column.id));
                  const lines = view.map((row) =>
                    chosen
                      .map((column) => `"${column.cell(row).replace(/"/g, '""')}"`)
                      .join(",")
                  );
                  const blob = new Blob(
                    [[chosen.map((column) => column.label).join(","), ...lines].join("\n")],
                    { type: "text/csv" }
                  );
                  const url = URL.createObjectURL(blob);
                  const link = document.createElement("a");
                  link.href = url;
                  link.download = "qoc-calls.csv";
                  link.click();
                  URL.revokeObjectURL(url);
                  setExportOpen(false);
                }}
              >
                Download
              </button>
            </div>
          ) : null}
        </div>
      </div>

      <div className="chart-grid">
        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "340ms" }}
        >
          <div className="card-head">
            <h2>Score trend</h2>
          </div>
          {trend.length ? (
            <DualScoreChart data={trend} />
          ) : (
            <p className="empty-panel">No scored sessions yet.</p>
          )}
        </section>

        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "380ms" }}
        >
          <div className="card-head">
            <h2>Satisfaction</h2>
          </div>
          {satisfactionData.length ? (
            <div className="outcome-layout">
              <MetricDonut data={satisfactionData} />
              <ul className="legend-list">
                {satisfactionData.map((d) => (
                  <li key={d.name}>
                    <span className="legend-swatch-row">
                      <i className="legend-swatch" style={{ background: d.color }} />
                      {d.name}
                    </span>
                    <em>{d.value}</em>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="empty-panel">No satisfaction scores yet.</p>
          )}
        </section>

        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "420ms" }}
        >
          <div className="card-head">
            <h2>Products</h2>
          </div>
          {catData.length ? (
            <MetricBarChart data={catData} />
          ) : (
            <p className="empty-panel">No product mix yet.</p>
          )}
        </section>

        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "440ms" }}
        >
          <div className="card-head">
            <h2>Sentiment</h2>
          </div>
          {sentimentData.length ? (
            <div className="outcome-layout">
              <MetricDonut data={sentimentData} />
              <ul className="legend-list">
                {sentimentData.map((d) => (
                  <li key={d.name}>
                    <span className="legend-swatch-row">
                      <i className="legend-swatch" style={{ background: d.color }} />
                      {d.name}
                    </span>
                    <em>{d.value}</em>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="empty-panel">No sentiment yet.</p>
          )}
        </section>
      </div>

      <section className="card reveal">
        <div className="card-head">
          <h2>By agent</h2>
        </div>
        <RollupTable label="Agent" rows={agentRollups(view)} />
      </section>

      <section className="card reveal">
        <div className="card-head">
          <h2>By campaign</h2>
        </div>
        <RollupTable label="Campaign" rows={rollupRows(view, (row) => row.campaign || "No campaign")} />
      </section>

      <section className="card reveal">
        <div className="card-head">
          <h2>By team</h2>
        </div>
        <RollupTable label="Team" rows={rollupRows(view, (row) => row.team || "No team")} />
      </section>

      <section className="card reveal">
        <div className="card-head">
          <h2>Red-flag phrases</h2>
        </div>
        {view.some((row) => (row.red_flags || []).length) ? (
          <ul className="call-notes-points">
            {view
              .filter((row) => (row.red_flags || []).length)
              .map((row) => (
                <li key={row.id}>
                  <button type="button" className="linkish" onClick={() => onOpenRun(row.id)}>
                    {(row.source_name || "").replace(/\.(mp3|wav|m4a)$/i, "")}
                  </button>
                  {` · ${(row.red_flags || []).join(", ")}`}
                  {shownAgent(row.officer_name, row.officer_id) === "—"
                    ? ""
                    : ` · ${shownAgent(row.officer_name, row.officer_id)}`}
                </li>
              ))}
          </ul>
        ) : (
          <p className="muted">No red-flag phrase in the calls on screen.</p>
        )}
      </section>

      <section className="card reveal">
        <div className="card-head">
          <h2>Coming back</h2>
        </div>
        {recurringIssues(view).length ? (
          <ul className="call-notes-points">
            {recurringIssues(view).map((item) => (
              <li key={item.label}>
                {item.label} · {item.count} calls
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">No complaint or request has come back more than once.</p>
        )}
      </section>

      {moodRows.length ? (
        <section className="card reveal">
          <div className="card-head">
            <h2>Mood dropped</h2>
          </div>
          <ul className="call-notes-points">
            {moodRows.map((row) => (
              <li key={row.id}>
                <button type="button" className="linkish" onClick={() => onOpenRun(row.id)}>
                  {(row.source_name || "").replace(/\.(mp3|wav|m4a)$/i, "")}
                </button>
                {row.mood_drop_at ? ` at ${row.mood_drop_at}` : ""}
                {shownAgent(row.officer_name, row.officer_id) === "—"
                  ? ""
                  : ` · ${shownAgent(row.officer_name, row.officer_id)}`}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {coverage ? (
        <section className="card reveal">
          <div className="card-head">
            <h2>Agents not in the sample</h2>
          </div>
          {coverage.listed === 0 ? (
            <p className="muted">
              Add the agent list in Directory. Until then, the sample is only the calls someone uploads.
            </p>
          ) : coverage.missing.length === 0 ? (
            <p className="muted">Every agent on the list has an evaluated call.</p>
          ) : (
            <ul className="call-notes-points">
              {coverage.missing.map((agent) => (
                <li key={agent.id}>{agent.name}</li>
              ))}
            </ul>
          )}
        </section>
      ) : null}

      <section className="card reveal">
        <div className="card-head">
          <h2>Learning plans</h2>
        </div>
        {plans.length ? (
          <ul className="call-notes-points">
            {plans.map((plan) => (
              <li key={plan.agent}>
                <strong>{plan.agent}.</strong> {plan.text}
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">No repeated gap on the calls in this view.</p>
        )}
      </section>

      {coachingRows.length ? (
        <section className="card reveal" style={{ ["--reveal-delay" as string]: "480ms" }}>
          <div className="card-head">
            <h2>Coaching</h2>
          </div>
          <ul className="call-notes-points">
            {coachingRows.slice(0, 8).map((row) => (
              <li key={row.id}>
                <strong>{row.source_name.replace(/\.(mp3|wav|m4a)$/i, "")}</strong> {row.coaching}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <section
        className="card reveal"
        style={{ ["--reveal-delay" as string]: "500ms" }}
      >
        <div className="card-head">
          <h2>All calls</h2>
        </div>
        {view.length === 0 ? (
          <p className="empty">No calls match.</p>
        ) : (
          <RecentTable
            rows={view}
            selectedId={selectedId}
            onOpenRun={onOpenRun}
            onDeleteRun={onDeleteRun}
            canDelete={canDelete}
          />
        )}
      </section>
    </div>
  );
}

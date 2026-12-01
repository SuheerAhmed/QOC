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
import { DONUT, DualScoreChart, MetricBarChart, MetricDonut } from "./charts";
import IconButton, { TrashIcon } from "./IconButton";
import { formatWhen, humanLabel } from "./format";
import type {
  AiHighlightItem,
  AiHighlights,
  Dashboard as Dash,
  RunSummary,
} from "./types";

type RecentSortKey =
  | "call"
  | "category"
  | "outcome"
  | "qacc"
  | "ai"
  | "revised"
  | "status"
  | "when";

type SortLevel = { key: RecentSortKey; dir: "asc" | "desc" };

const DEFAULT_PAGE_SIZE = 10;
const MIN_PAGE_SIZE = 1;
const MAX_PAGE_SIZE = 500;
const DEFAULT_SORT: SortLevel[] = [{ key: "when", dir: "desc" }];

function defaultDirFor(col: RecentSortKey): "asc" | "desc" {
  return col === "when" || col === "qacc" || col === "ai" || col === "revised"
    ? "desc"
    : "asc";
}

function recentSortValue(r: RunSummary, key: RecentSortKey): string | number {
  switch (key) {
    case "call":
      return (r.call_id || r.source_name || "").toLowerCase();
    case "category":
      return (r.call_category || "").toLowerCase();
    case "outcome":
      return (r.classification_label || r.classification || "").toLowerCase();
    case "qacc":
      return r.qacc_overall ?? -Infinity;
    case "ai":
      return r.ai_overall ?? -Infinity;
    case "revised":
      return r.confirmed_score ?? r.proposed_revised_score ?? -Infinity;
    case "status":
      return statusChip(r).label.toLowerCase();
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
}: {
  rows: RunSummary[];
  selectedId: string | null;
  onOpenRun: (id: string) => void;
  onDeleteRun: (id: string, label?: string) => void;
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
                label="Category"
                col="category"
                level={levelFor("category")}
                priority={priorityFor("category")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Outcome"
                col="outcome"
                level={levelFor("outcome")}
                priority={priorityFor("outcome")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="QACC"
                col="qacc"
                level={levelFor("qacc")}
                priority={priorityFor("qacc")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="AI"
                col="ai"
                level={levelFor("ai")}
                priority={priorityFor("ai")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Revised"
                col="revised"
                level={levelFor("revised")}
                priority={priorityFor("revised")}
                multiActive={sortLevels.length > 1}
                onToggle={onToggleSort}
                onFlipDir={onFlipDir}
              />
              <SortTh
                label="Status"
                col="status"
                level={levelFor("status")}
                priority={priorityFor("status")}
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
              <th aria-label="Actions" />
            </tr>
          </thead>
          <tbody>
            {pageRows.length === 0 ? (
              <tr className="empty-row">
                <td colSpan={9}>
                  <p className="empty">No rows match the current filters.</p>
                </td>
              </tr>
            ) : (
              pageRows.map((r: RunSummary) => {
                const chip = statusChip(r);
                return (
                  <tr
                    key={r.id}
                    className={r.id === selectedId ? "active" : undefined}
                    onClick={() => onOpenRun(r.id)}
                  >
                    <td>
                      <strong>{r.call_id || r.source_name}</strong>
                      <div className="muted-cell">
                        {r.officer_name || r.officer_id || "—"}
                      </div>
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
                    <td className="ai-score-cell">
                      <AiScoreHover score={r.ai_overall} highlights={r.ai_highlights} />
                    </td>
                    <td className="mono">
                      {r.confirmed_score ?? r.proposed_revised_score ?? "—"}
                    </td>
                    <td>
                      <span className={`chip chip-${chip.tone}`}>{chip.label}</span>
                    </td>
                    <td className="muted-cell">
                      {formatWhen(r.updated_at || r.created_at)}
                    </td>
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

function statusChip(r: RunSummary) {
  if (r.classification === "unable_to_evaluate") return { tone: "bad", label: "Unable" };
  if (r.provisional === false) return { tone: "good", label: "Final" };
  if (r.classification === "pending_review" || r.review_status === "pending_review")
    return { tone: "warn", label: "Pending review" };
  if (r.discrepancy_count && r.discrepancy_count > 0)
    return { tone: "warn", label: r.review_status || "Provisional" };
  return { tone: "default", label: r.review_status || "Provisional" };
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

function downloadMis(format: "csv" | "xlsx") {
  const a = document.createElement("a");
  a.href = `/api/dashboard/mis-export?format=${format}`;
  a.download = "";
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

type FieldDot = {
  bx: number;
  by: number;
  z: number;
  accent: boolean;
};

function MisHeroBanner({
  avgQacc,
  avgAi,
  sampleCount,
  onEvaluate,
}: {
  avgQacc: number;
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
          <div className="mis-hero-proof-row">
            <em>Original QACC</em>
            <strong className="num">
              <AnimatedNumber value={Math.round(avgQacc)} />
              <span className="mis-hero-proof-unit">/100</span>
            </strong>
          </div>
          <div className="mis-hero-proof-row mis-hero-proof-ai">
            <em>QACE AI score</em>
            <strong className="num">
              <AnimatedNumber value={Math.round(avgAi)} />
              <span className="mis-hero-proof-unit">/100</span>
            </strong>
          </div>
          <p className="mis-hero-proof-caption">
            Mean quality scores — not run counts. QACC is the bank original; AI is the
            secondary re-score.
          </p>
        </div>
      </div>
      <div className="mis-hero-copy">
        <div className="mis-hero-brand">
          <img
            className="mis-hero-mark"
            src="/brand/bank-alfalah-mark.svg"
            alt="Bank Alfalah"
            width={48}
            height={48}
            decoding="async"
          />
          <span className="mis-hero-product">QACE</span>
        </div>
        <h1 className="mis-hero-title">Secondary evaluation you can trust</h1>
        <p className="mis-hero-sub">
          AI re-scores Urdu contact-centre calls against QACC — discrepancies ready for human
          review.
        </p>
        {onEvaluate ? (
          <div className="mis-hero-actions">
            <button type="button" className="run mis-hero-cta" onClick={onEvaluate}>
              Re-evaluate a call
            </button>
          </div>
        ) : null}
      </div>
    </section>
  );
}

export default function Dashboard({
  data,
  error,
  onRetry,
  onOpenRun,
  onDeleteRun,
  onEvaluate,
  selectedId,
}: Props) {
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

  const scorePairs = data.score_pairs || [];
  const scoreSample =
    scorePairs.length > 0 ? scorePairs.length : trend.length > 0 ? trend.length : t.evaluated;
  const avgQacc =
    scorePairs.length > 0
      ? scorePairs.reduce((s, p) => s + Number(p.qacc_overall ?? 0), 0) / scorePairs.length
      : trend.length > 0
        ? trend.reduce((s, p) => s + p.qacc, 0) / trend.length
        : 0;
  const avgAi =
    scorePairs.length > 0
      ? scorePairs.reduce((s, p) => s + Number(p.ai_overall ?? 0), 0) / scorePairs.length
      : trend.length > 0
        ? trend.reduce((s, p) => s + p.ai, 0) / trend.length
        : 0;

  return (
    <div className="insights">
      <MisHeroBanner
        avgQacc={avgQacc}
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
          label="Gaps"
          value={t.with_discrepancies}
          hint={`${t.discrepancy_rate_pct}% discrepancy rate`}
          tone="amber"
          icon={I.delta}
          delay={180}
        />
        <Kpi
          label="Pending"
          value={t.pending_review}
          hint="Awaiting review"
          tone="brand"
          icon={I.clock}
          delay={220}
        />
        <Kpi
          label="Confirmed"
          value={t.confirmed_adjustments}
          hint="Finalized by QACE"
          tone="neutral"
          icon={I.stamp}
          delay={260}
        />
      </div>

      <section
        className="card mis-ops reveal"
        style={{ ["--reveal-delay" as string]: "300ms" }}
      >
        <div className="card-head mis-ops-head">
          <div className="mis-ops-titles">
            <h2>Turnaround</h2>
            <span>SLA {tat?.sla_minutes ?? 30} min</span>
          </div>
          <div className="mis-export">
            <button type="button" className="btn-secondary" onClick={() => downloadMis("csv")}>
              Export CSV
            </button>
            <button type="button" className="btn-secondary" onClick={() => downloadMis("xlsx")}>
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

      <div className="chart-grid">
        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "340ms" }}
        >
          <div className="card-head">
            <h2>QACC vs AI</h2>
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
            <h2>Outcomes</h2>
          </div>
          {classData.length ? (
            <div className="outcome-layout">
              <MetricDonut data={classData} />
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
            <p className="empty-panel">No outcomes to chart.</p>
          )}
        </section>

        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "420ms" }}
        >
          <div className="card-head">
            <h2>Categories</h2>
          </div>
          {catData.length ? (
            <MetricBarChart data={catData} />
          ) : (
            <p className="empty-panel">No category mix yet.</p>
          )}
        </section>

        <section
          className="card chart-card reveal"
          style={{ ["--reveal-delay" as string]: "460ms" }}
        >
          <div className="card-head">
            <h2>Parameter gaps</h2>
          </div>
          {paramData.length ? (
            <MetricBarChart data={paramData} />
          ) : (
            <p className="empty-panel">No parameter gaps yet.</p>
          )}
        </section>
      </div>

      <section
        className="card reveal"
        style={{ ["--reveal-delay" as string]: "500ms" }}
      >
        <div className="card-head">
          <h2>All calls</h2>
        </div>
        {data.recent.length === 0 ? (
          <p className="empty">No completed runs yet.</p>
        ) : (
          <RecentTable
            rows={data.recent}
            selectedId={selectedId}
            onOpenRun={onOpenRun}
            onDeleteRun={onDeleteRun}
          />
        )}
      </section>
    </div>
  );
}

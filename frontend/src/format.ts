export function formatWhen(iso?: string | null) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatDuration(seconds?: number | null) {
  if (seconds == null || Number.isNaN(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  const m = Math.floor(s / 60);
  const r = s % 60;
  const h = Math.floor(m / 60);
  const mm = m % 60;
  if (h) return `${h}h ${mm}m ${r}s`;
  if (m) return `${m}m ${r}s`;
  return `${r}s`;
}

export function labelFor(
  options: { id: string; label: string }[],
  id: string | undefined,
  fallback = "—"
) {
  if (!id) return fallback;
  return options.find((o) => o.id === id)?.label || id;
}

export function dimLabel(key: string) {
  return key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Snake_case / API keys / long BRD labels → short readable MIS labels. */
export function humanLabel(raw: string) {
  const known: Record<string, string> = {
    no_discrepancy: "No discrepancy",
    "No discrepancy identified": "No discrepancy",
    discrepancy_score_impact: "Score impact",
    "Discrepancy identified — score impact": "Score impact",
    discrepancy_no_score_impact: "No score impact",
    "Discrepancy identified — no overall score impact": "No score impact",
    pending_review: "Pending review",
    "Pending review": "Pending review",
    unable_to_evaluate: "Unable to evaluate",
    "Unable to evaluate": "Unable to evaluate",
    evaluation_completed: "Evaluation completed",
    "Evaluation completed": "Evaluation completed",
  };
  if (known[raw]) return known[raw];
  if (!raw.includes("_")) return raw;
  return dimLabel(raw);
}

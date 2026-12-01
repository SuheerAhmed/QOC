import type { CriteriaTemplate } from "./types";

const CATEGORIES = new Set(["inbound", "outbound", "online_authorization"]);

export type ManifestRow = {
  filename: string;
  call_id: string;
  officer_id: string;
  officer_name: string;
  call_category: string;
  qacc_overall: number;
  qacc_scores: Record<string, number | null>;
};

function templateFor(
  category: string,
  templates: CriteriaTemplate[]
): CriteriaTemplate | undefined {
  return templates.find((t) => t.category === category);
}

function parseOverall(raw: unknown): number | null {
  if (raw === null || raw === undefined || raw === "") return null;
  const n = typeof raw === "number" ? raw : Number(String(raw).trim());
  if (!Number.isFinite(n) || n < 0 || n > 100) return null;
  return n;
}

function scoreFromRaw(
  raw: unknown,
  max: number
): { ok: true; value: number } | { ok: false; reason: string } {
  if (raw === null || raw === undefined || String(raw).trim() === "") {
    return { ok: false, reason: "missing" };
  }
  const n = typeof raw === "number" ? raw : Number(String(raw).trim());
  if (!Number.isFinite(n)) return { ok: false, reason: "not a number" };
  if (n < 0 || n > max) return { ok: false, reason: `out of range 0–${max}` };
  return { ok: true, value: n };
}

function normalizeName(name: string): string {
  return name.trim().toLowerCase();
}

/** Parse CSV or JSON manifest text into rows keyed by lowercase filename. */
export function parseManifestText(raw: string): {
  rows: Map<string, Record<string, unknown>>;
  error?: string;
} {
  const text = raw.trim();
  if (!text) return { rows: new Map(), error: "Manifest is empty" };

  if (text[0] === "[" || text[0] === "{") {
    let data: unknown;
    try {
      data = JSON.parse(text);
    } catch (e) {
      return {
        rows: new Map(),
        error: `Invalid JSON: ${e instanceof Error ? e.message : "parse error"}`,
      };
    }
    const list: Record<string, unknown>[] = [];
    if (Array.isArray(data)) {
      for (const item of data) {
        if (item && typeof item === "object" && !Array.isArray(item)) {
          list.push(item as Record<string, unknown>);
        }
      }
    } else if (data && typeof data === "object") {
      for (const [k, v] of Object.entries(data as Record<string, unknown>)) {
        if (v && typeof v === "object" && !Array.isArray(v)) {
          list.push({ filename: k, ...(v as Record<string, unknown>) });
        }
      }
    } else {
      return { rows: new Map(), error: "JSON must be an array or object of rows" };
    }
    const rows = new Map<string, Record<string, unknown>>();
    for (const r of list) {
      const name = String(r.filename || r.file || r.source_name || "").trim();
      if (!name) {
        return { rows: new Map(), error: "Each JSON row needs filename" };
      }
      rows.set(normalizeName(name), { ...r, filename: name });
    }
    if (!rows.size) return { rows: new Map(), error: "JSON has no usable rows" };
    return { rows };
  }

  // CSV
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 2) {
    return { rows: new Map(), error: "CSV needs a header row and at least one data row" };
  }
  const parseLine = (line: string): string[] => {
    const out: string[] = [];
    let cur = "";
    let inQ = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (inQ) {
        if (ch === '"' && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else if (ch === '"') inQ = false;
        else cur += ch;
      } else if (ch === '"') inQ = true;
      else if (ch === ",") {
        out.push(cur);
        cur = "";
      } else cur += ch;
    }
    out.push(cur);
    return out.map((c) => c.trim());
  };

  const headers = parseLine(lines[0]).map((h) => h.trim());
  if (!headers.some((h) => ["filename", "file", "source_name"].includes(h.toLowerCase()))) {
    return { rows: new Map(), error: "CSV must include a filename column" };
  }
  const rows = new Map<string, Record<string, unknown>>();
  for (let li = 1; li < lines.length; li++) {
    const cols = parseLine(lines[li]);
    if (cols.every((c) => !c)) continue;
    const obj: Record<string, unknown> = {};
    headers.forEach((h, i) => {
      obj[h] = cols[i] ?? "";
    });
    const name = String(obj.filename || obj.file || obj.source_name || "").trim();
    if (!name) {
      return { rows: new Map(), error: `CSV row ${li + 1}: missing filename` };
    }
    rows.set(normalizeName(name), { ...obj, filename: name });
  }
  if (!rows.size) return { rows: new Map(), error: "CSV has no data rows" };
  return { rows };
}

function validateRowContent(
  label: string,
  row: Record<string, unknown>,
  templates: CriteriaTemplate[]
): string[] {
  const errs: string[] = [];
  const callId = String(row.call_id || "").trim();
  const officer = String(row.officer_id || "").trim();
  const officerName = String(row.officer_name || "").trim();
  const category = String(row.call_category || "").trim().toLowerCase();
  const overall = parseOverall(row.qacc_overall);

  if (!callId) errs.push(`${label}: call_id is required`);
  if (!officer) errs.push(`${label}: officer_id is required`);
  if (!officerName) errs.push(`${label}: officer_name is required`);
  if (!category) errs.push(`${label}: call_category is required`);
  else if (!CATEGORIES.has(category)) {
    errs.push(
      `${label}: call_category must be inbound, outbound, or online_authorization (got “${category}”)`
    );
  }
  if (overall === null) errs.push(`${label}: qacc_overall must be a number 0–100`);

  const tmpl = templateFor(category, templates);
  const scoresRaw =
    row.qacc_scores && typeof row.qacc_scores === "object" && !Array.isArray(row.qacc_scores)
      ? (row.qacc_scores as Record<string, unknown>)
      : row;

  for (const p of tmpl?.parameters || []) {
    if (p.allow_na) continue;
    const raw = scoresRaw[p.id];
    const parsed = scoreFromRaw(raw, p.max_points);
    if (!parsed.ok) {
      errs.push(`${label}: ${p.id} is required (0–${p.max_points})`);
    }
  }
  return errs;
}

/** Validate manifest against selected audio files + criteria templates. */
export function validateBatchManifest(
  manifestText: string,
  files: File[],
  templates: CriteriaTemplate[]
): { ok: boolean; errors: string[] } {
  if (!files.length) return { ok: false, errors: ["Select at least one audio file"] };
  const { rows, error } = parseManifestText(manifestText);
  if (error) return { ok: false, errors: [error] };

  const errors: string[] = [];
  const fileNames = files.map((f) => f.name);
  for (const name of fileNames) {
    const key = normalizeName(name);
    const stem = normalizeName(name.replace(/\.[^.]+$/, ""));
    const row = rows.get(key) || rows.get(stem);
    if (!row) {
      errors.push(`No manifest row for “${name}”`);
      continue;
    }
    errors.push(...validateRowContent(name, row, templates));
  }

  // Extra manifest rows not in upload — warn only if user uploaded files
  for (const [key, row] of rows) {
    const fname = String(row.filename || key);
    const matched = fileNames.some((n) => {
      const nk = normalizeName(n);
      const stem = normalizeName(n.replace(/\.[^.]+$/, ""));
      return nk === key || stem === key || normalizeName(fname) === nk;
    });
    if (!matched) {
      errors.push(`Manifest has “${fname}” but that file was not selected`);
    }
  }

  return { ok: errors.length === 0, errors };
}

/** Defaults form complete enough to run batch without a manifest. */
export function validateBatchDefaults(
  officerId: string,
  officerName: string,
  callCategory: string,
  qaccOverall: string,
  paramScores: Record<string, string>,
  templates: CriteriaTemplate[]
): { ok: boolean; errors: string[] } {
  const errors: string[] = [];
  if (!officerId.trim()) errors.push("Officer ID is required");
  if (!officerName.trim()) errors.push("Officer name is required");
  if (!CATEGORIES.has(callCategory)) errors.push("Call category is required");
  const overall = parseOverall(qaccOverall);
  if (overall === null) errors.push("Overall QACC score (0–100) is required");

  const tmpl = templateFor(callCategory, templates);
  for (const p of tmpl?.parameters || []) {
    if (p.allow_na) continue;
    const parsed = scoreFromRaw(paramScores[p.id], p.max_points);
    if (!parsed.ok) errors.push(`${p.name} score is required (0–${p.max_points})`);
  }
  return { ok: errors.length === 0, errors };
}

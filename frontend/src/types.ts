export type Option = { id: string; label: string; detail?: string; backend?: string };

export type CriteriaParam = {
  id: string;
  name: string;
  max_points: number;
  rule: string;
  allow_na?: boolean;
};

export type CriteriaTemplate = {
  category: string;
  label: string;
  version: string;
  parameters: CriteriaParam[];
};

export type ParamScore = {
  id: string;
  name: string;
  max_points: number;
  rule?: string;
  outcome?: string;
  score?: number | null;
  confidence?: number;
  evidence?: string;
  timestamp?: string;
  explanation?: string;
  missing?: boolean;
};

export type Comparison = {
  id: string;
  name: string;
  max_points: number;
  rule?: string;
  qacc_score?: number | null;
  qacc_outcome?: string;
  ai_score?: number | null;
  ai_outcome?: string;
  ai_confidence?: number;
  discrepancy: boolean;
  score_delta?: number | null;
  evidence?: string;
  timestamp?: string;
  explanation?: string;
  agreement?: boolean;
};

export type Reevaluation = {
  schema?: string;
  call_id?: string | null;
  officer_id?: string | null;
  officer_name?: string | null;
  call_category?: string;
  call_category_label?: string;
  criteria_version?: string;
  parameters?: CriteriaParam[];
  qacc?: {
    overall?: number | null;
    parameter_scores?: Record<string, ParamScore>;
    derived_overall?: number | null;
  };
  ai?: {
    overall?: number | null;
    parameter_scores?: Record<string, ParamScore>;
    summary?: string;
  };
  insights?: CallInsights;
  comparisons?: Comparison[];
  discrepancies?: Comparison[];
  proposed_revised_score?: number | null;
  score_impact?: boolean;
  classification?: string;
  classification_label?: string;
  exception_reason?: string;
  review_status?: string;
  confirmed_score?: number | null;
  provisional?: boolean;
  review?: {
    decision?: string;
    reviewer?: string;
    reason?: string;
    at?: string;
  } | null;
};

export type CallInsights = {
  key_points?: string[];
  sentiment?: string;
  keywords?: string[];
  call_nature?: string;
  product?: string;
  coaching?: string;
  csat?: string;
  fcr?: string;
  repeat_caller?: string;
  script_adherence?: string;
  script_note?: string;
  script_steps?: { text: string; said: boolean; in_order: boolean }[];
  issue?: string;
  request?: string;
  commitment?: string;
  next_step?: string;
  sentiment_path?: { at: string; sentiment: string }[];
  mood_drop?: boolean;
  mood_drop_at?: string;
  red_flags?: string[];
  escalation?: boolean;
  frustration?: boolean;
  appreciation?: boolean;
};

export type CallTiming = {
  duration_sec?: number | null;
  speech_sec?: number | null;
  silence_pct?: number | null;
  silence_sec?: number | null;
  hold_time_s?: number | null;
  call_datetime?: string | null;
};

export type JobResult = {
  file: string;
  source_name?: string;
  stt_engine: string;
  llm_model: string;
  bullets?: string[];
  dialogue?: string;
  turn_count?: number;
  call_timing?: CallTiming;
  reevaluation?: Reevaluation;
  processing_seconds?: number | null;
  processing_label?: string | null;
};

export type Job = {
  id: string;
  status: string;
  stage?: string;
  progress?: number;
  message?: string;
  source_name?: string;
  stt_engine?: string;
  llm_model?: string;
  call_id?: string;
  officer_id?: string;
  officer_name?: string;
  call_category?: string;
  batch_id?: string | null;
  batch_index?: number | null;
  batch_total?: number | null;
  result?: JobResult | null;
  notes?: string;
  error?: string | null;
};

export type AiHighlightItem = {
  name: string;
  outcome?: string;
  note?: string;
  score?: number | null;
  max_points?: number | null;
};

export type AiHighlights = {
  summary?: string;
  positive?: AiHighlightItem[];
  negative?: AiHighlightItem[];
};

export type RunSummary = {
  id: string;
  status?: string;
  stage?: string;
  progress?: number;
  message?: string;
  source_name: string;
  file?: string;
  call_id?: string;
  officer_id?: string;
  officer_name?: string;
  campaign?: string | null;
  team?: string | null;
  call_category?: string;
  product?: string | null;
  call_nature?: string | null;
  sentiment?: string | null;
  csat?: string | null;
  fcr?: string | null;
  keywords?: string[];
  coaching?: string | null;
  mood_drop?: boolean;
  mood_drop_at?: string | null;
  red_flags?: string[];
  escalation?: boolean;
  frustration?: boolean;
  appreciation?: boolean;
  issue?: string | null;
  script_adherence?: string | null;
  notes?: string | null;
  stt_engine?: string;
  llm_model?: string;
  turn_count?: number;
  created_at?: string;
  updated_at?: string;
  processing_seconds?: number | null;
  processing_label?: string | null;
  classification?: string;
  classification_label?: string;
  qacc_overall?: number | null;
  ai_overall?: number | null;
  proposed_revised_score?: number | null;
  confirmed_score?: number | null;
  review_status?: string;
  provisional?: boolean;
  discrepancy_count?: number;
  ai_highlights?: AiHighlights | null;
  batch_id?: string | null;
  batch_index?: number | null;
  batch_total?: number | null;
  batch_label?: string | null;
  queue_position?: number | null;
};

export type MisTat = {
  sla_minutes: number;
  sample_count: number;
  avg_seconds: number | null;
  median_seconds: number | null;
  p90_seconds: number | null;
  avg_label: string | null;
  median_label: string | null;
  p90_label: string | null;
  within_sla_count: number;
  within_sla_pct: number;
};

export type ScorePair = {
  id: string;
  call_id?: string | null;
  source_name?: string;
  officer_id?: string | null;
  officer_name?: string | null;
  call_category?: string | null;
  qacc_overall?: number | null;
  ai_overall?: number | null;
  delta?: number | null;
  classification?: string;
  classification_label?: string;
  discrepancy_count?: number;
  review_status?: string;
  tat_seconds?: number | null;
  tat_label?: string | null;
  processing_seconds?: number | null;
  processing_label?: string | null;
  queue_wait_seconds?: number | null;
};

export type Dashboard = {
  totals: {
    received: number;
    evaluated: number;
    unable_to_evaluate: number;
    with_discrepancies: number;
    discrepancy_rate_pct: number;
    pending_review: number;
    proposed_adjustments: number;
    confirmed_adjustments: number;
  };
  tat?: MisTat;
  status_mix?: { key: string; label: string; count: number; pct: number }[];
  classification_breakdown: { label: string; count: number; pct?: number; key?: string }[];
  category_breakdown: { label: string; count: number }[];
  sentiment_breakdown?: { label: string; count: number }[];
  csat_breakdown?: { label: string; count: number }[];
  fcr_breakdown?: { label: string; count: number }[];
  parameter_discrepancies: { label: string; count: number }[];
  score_pairs?: ScorePair[];
  recent: RunSummary[];
  agent_coverage?: { listed: number; missing: { id: string; name: string }[] } | null;
};

export type BatchItem = {
  job_id: string;
  source_name?: string;
  call_id?: string;
  status?: string;
  stage?: string;
  progress?: number;
  message?: string;
  classification?: string;
};

export type Batch = {
  id: string;
  status: string;
  stage?: string;
  progress?: number;
  message?: string;
  total?: number;
  completed?: number;
  failed?: number;
  current_file?: string | null;
  job_ids?: string[];
  items?: BatchItem[];
};

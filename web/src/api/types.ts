/**
 * TypeScript copies of the Pydantic models in src/schemas.py, as the API sends them (JSON:
 * dates are ISO strings, `None` is `null`). Keep the field names identical to the Python side.
 *
 * The last section (CheckRun and friends) is the web API's own contract. It is not in
 * schemas.py: src/app/runs.py builds it.
 */

// ------------------------------------------------------------------------------ labels

export const LABELS = [
  'Supported',
  'Refuted',
  'Not Enough Evidence',
  'Conflicting Evidence/Cherrypicking',
] as const
export type Label = (typeof LABELS)[number]
export type OverallLabel = Label | 'Opinion'

export type Stance = 'supports' | 'refutes' | 'context'
export type Side = 'supporter' | 'skeptic'
export type Phase = 'opening' | 'rebuttal' | 'closing'
export type StopReason =
  | 'no_evidence'
  | 'concede'
  | 'max_rounds'
  | 'token_budget'
  | 'time_budget'
  | 'error'
export type StrongerSide = 'supporter' | 'skeptic' | 'both' | 'neither'
export type ToolName = 'web_search' | 'wikipedia_search' | 'scholar_search'

// ------------------------------------------------------------------------------ input

export type MediaKind = 'image' | 'audio' | 'video'

/** A file sent with a post (only its local path on the server; never the bytes). */
export interface MediaItem {
  kind: MediaKind
  path: string
  mime: string // from the file's content
}

export interface Post {
  post_id: string
  text: string // may be empty when only media was sent
  claim_date: string | null
  source: string // "live" | "averitec" | ...
  ks_claim_id: number | null
  media?: MediaItem[] // missing in checks recorded before the Media Agent
}

/** What the Media Agent read from one MediaItem (same order as post.media). */
export interface MediaNote {
  kind: MediaKind
  visible_text: string // image: text read from it, verbatim
  description: string // image: what it shows
  transcript: string // audio / video: the speech
  language: string | null
  seconds: number | null // audio: full length
  truncated: boolean // audio: only the first part was transcribed
  error: string | null // this item could not be read
}

export interface Claim {
  claim_id: string
  post_id: string
  text: string
  original_span: string
  claim_date: string | null
  rank: number // 0 = most important
}

// ------------------------------------------------------------------------------ debate

export interface SearchQuery {
  tool: ToolName
  query: string
  purpose: string
}

export interface EvidenceQuote {
  evidence_id: string
  claim_id: string
  claim_text: string
  quote: string
  url: string
  title: string
  published_date: string | null
  stance: Stance
  note: string
  found_by: string // "supporter" | "skeptic" | "single_agent" | ...
  round: number
  source_tool: string
  backend: string // "tavily" | "knowledge_store" | "wikipedia" | "semantic_scholar" | "fake"
  query: string
  rebuts: string[]
  verbatim: boolean
  run_id: string
  created_at: string
}

export interface DebateTurnRecord {
  side: Side
  round: number
  phase: Phase
  argument: string
  queries: SearchQuery[]
  targets: string[]
  concede: boolean
  n_evidence_found: number
}

export interface DebateResult {
  claim_id: string
  claim_text: string
  turns: DebateTurnRecord[]
  evidence: EvidenceQuote[]
  stop_reason: StopReason
  rounds_completed: number
}

// ------------------------------------------------------------------------------ judges

export interface EvidenceReview {
  evidence_id: string
  relevance: 'direct' | 'partial' | 'irrelevant'
  stance: Stance
  reliability: 'reliable' | 'unclear' | 'unreliable'
  note: string
}

export interface SubJudgeVerdict {
  claim_id: string
  claim_text: string
  evidence_review: EvidenceReview[]
  stronger_side: StrongerSide
  reasoning: string
  weights: Record<Label, number> // sums to 100
  top_label: Label
  key_evidence_ids: string[]
  side_label_mismatch: boolean
  decided_by: 'llm' | 'rule'
  stop_reason: StopReason
}

export interface ClaimResult {
  claim: Claim
  debate: DebateResult
  sub_verdict: SubJudgeVerdict
  tokens: number
  seconds: number
  error: string | null
}

export interface CrossClaimLink {
  kind: string // "shared_evidence" | "contradiction" | "dependency" | "other"
  claim_ids: string[]
  evidence_ids: string[]
  note: string
}

export interface FinalClaimVerdict {
  claim_id: string
  claim_text: string
  label: Label
  confidence: number
  stronger_side: StrongerSide
  reasoning: string
  key_evidence_ids: string[]
  sub_judge_label: Label
  overrode_sub_judge: boolean
  decided_by: 'llm' | 'rule' | 'fallback' | 'human'
}

export interface MainJudgeVerdict {
  post_id: string
  cross_claim: CrossClaimLink[]
  claims: FinalClaimVerdict[]
}

// ------------------------------------------------------------------------------ report + gate

export interface ReportClaimRow {
  claim_id: string
  claim_text: string
  label: Label
  reason: string
  evidence_ids: string[]
}

export interface Report {
  post_id: string
  overall_label: OverallLabel
  headline: string
  why: string
  strongest_source: string
  strongest_evidence_id: string | null
  claim_rows: ReportClaimRow[]
  full_report: string
  written_by: 'llm' | 'template'
}

export type CitationProblem =
  | 'unknown_id'
  | 'wrong_claim'
  | 'not_verbatim'
  | 'no_citation'
  | 'quote_not_at_url'
  | 'url_unreachable'

export interface CitationIssue {
  evidence_id: string
  where: string
  problem: CitationProblem
  blocking: boolean
}

export interface CitationCheckResult {
  passed: boolean
  n_cited: number
  issues: CitationIssue[]
  refetched: boolean
}

export interface GateDecision {
  deliver: boolean
  reasons: string[]
}

export type ReviewAction = 'approve' | 'edit' | 'reject'

export interface HumanReview {
  action: ReviewAction
  labels: Record<string, Label> // claim_id -> corrected label
  note: string
  reviewer: string
}

export interface TraceEvent {
  ts: string
  run_id: string
  event: string // "node_start" | "node_end" | "llm_call" | "tool_call" | "debate_turn" | ...
  agent?: string | null
  model?: string | null
  status: string
  latency_ms?: number | null
  input_tokens?: number | null
  output_tokens?: number | null
  data: Record<string, unknown>
}

// ------------------------------------------------------------------------------ web API

export type RunStatus =
  | 'running'
  | 'needs_review' // paused at human_review (interrupt)
  | 'delivered'
  | 'delivered_after_review'
  | 'rejected'
  | 'failed'

/** The human_review interrupt payload (main_graph.human_review_node). */
export interface ReviewRequest {
  reasons: string[]
  post: string
  overall_label: OverallLabel
  plain_answer: string
  claims: {
    claim_id: string
    claim: string
    label: Label
    confidence: number
    reasoning: string
  }[]
}

/** The graph state once the run has a report (needs_review or finished). */
export interface PostResult {
  media_notes?: MediaNote[] // missing in checks recorded before the Media Agent
  claims: Claim[]
  skipped: string[] // Claim Finder notes on parts of the post it did not check
  claim_results: ClaimResult[]
  verdict: MainJudgeVerdict
  report: Report
  citations: CitationCheckResult
  gate: GateDecision // before any human review
  review: HumanReview | null
}

export interface RunStats {
  seconds: number
  tokens: number
  input_tokens: number
  output_tokens: number
  llm_calls: number
  searches: number
  search_backends: string[]
  model: string
}

export interface CheckRun {
  id: string
  post: Post
  status: RunStatus
  created_at: string
  finished_at: string | null
  /** Known once the Claim Finder is done, so the progress view can name each claim. */
  claims: Claim[]
  result: PostResult | null
  review_request: ReviewRequest | null
  stats: RunStats | null
  /** Steps that failed while the pipeline carried on, in plain words. */
  problems: string[]
  error: string | null // why the run failed
  /** The single-agent baseline on the same claims; null until someone asks for it. */
  baseline?: BaselineResult | null // missing in demo mode and in older saved checks
  /** Demo mode: when the real check this replays was recorded. */
  recorded_at?: string
}

/** One claim as the single-agent baseline judged it (src/baselines/single_agent.py). */
export interface BaselineClaim {
  claim_id: string
  claim_text: string
  label: Label
  confidence: number
  reasoning: string
  key_evidence_ids: string[]
  evidence: EvidenceQuote[]
  stop_reason: string // "enough" | "no_queries" | "out_of_searches" | "max_rounds" | ...
  rounds_completed: number
  searches: number
  decided_by: 'llm' | 'rule'
  rule: string | null
  tokens: number
  seconds: number
  error: string | null
}

/** The side-by-side comparison (src/app/compare.py). Claims are in the check's claim order. */
export interface BaselineResult {
  status: 'running' | 'done' | 'failed'
  started_at: string
  finished_at: string | null
  overall_label: OverallLabel | null
  claims: BaselineClaim[]
  stats: Omit<RunStats, 'search_backends'> | null
  error: string | null
}

/** One line in a list of checks. */
export interface CheckSummary {
  id: string
  post: Post
  status: RunStatus
  created_at: string
  finished_at: string | null
  n_claims: number
  overall_label: OverallLabel | null
  reasons: string[] // why it waits for review
  error: string | null
}

export interface Health {
  ok: boolean
  problem: string | null // why no check can work
  model: string
  web_search_key: boolean
  langsmith: boolean // messages are also sent to LangSmith
  audio?: boolean // faster-whisper is installed (audio and video can be checked)
  media_limits?: MediaLimits
}

/** configs/budgets.yaml `media:` (the part the upload form shows). */
export interface MediaLimits {
  max_images: number
  max_image_mb: number
  max_audio_files: number
  max_audio_mb: number
  max_audio_seconds: number
}

export interface NewCheck {
  text: string
  claim_date: string | null
  files?: File[] // images / audio / video: sent as multipart
}

/**
 * Events streamed while a check runs: the pipeline's own TraceEvents, plus two the API adds:
 *   `claims`      data.claims: Claim[]          (right after the Claim Finder)
 *   `run_status`  data.status: RunStatus        (last event; the run is paused or finished)
 */
export type ProgressEvent = TraceEvent

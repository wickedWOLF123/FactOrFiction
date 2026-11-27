/**
 * Builds a complete, schema-shaped CheckRun from a short hand-written spec, applying the same
 * code rules as the pipeline (overall label, headline, gate reasons, citation counts).
 *
 * In spec text, `@e3` stands for the evidence with key "e3"; the builder swaps in its id.
 */
import { BUDGETS, HEADLINE, overallLabel } from '../../lib/rules'
import {
  LABELS,
  type CheckRun,
  type CitationProblem,
  type Claim,
  type ClaimResult,
  type DebateTurnRecord,
  type EvidenceQuote,
  type EvidenceReview,
  type FinalClaimVerdict,
  type Label,
  type Phase,
  type PostResult,
  type ReviewRequest,
  type RunStats,
  type Side,
  type Stance,
  type StopReason,
  type StrongerSide,
  type ToolName,
} from '../types'

export const MOCK_MODEL = 'gpt-5-nano'

export interface EvSpec {
  key: string
  by: Side
  round: number
  stance: Stance // the Evidence Reader's stance
  quote: string
  url: string
  title: string
  date?: string | null
  note: string
  tool?: ToolName
  backend?: string
  query: string
  verbatim?: boolean
  rebuts?: string[]
  /** The Sub-judge's own reading of this quote. */
  review: {
    relevance: EvidenceReview['relevance']
    stance?: Stance
    reliability: EvidenceReview['reliability']
    note: string
  }
}

export interface TurnSpec {
  side: Side
  round: number
  phase: Phase
  argument: string
  queries?: [ToolName, string, string][] // tool, query, purpose
  targets?: string[]
  concede?: boolean
}

export interface ClaimSpec {
  text: string
  span: string
  stop: StopReason
  roundsCompleted: number
  turns: TurnSpec[]
  evidence: EvSpec[]
  sub: {
    stronger: StrongerSide
    reasoning: string
    weights: [number, number, number, number] // Supported, Refuted, NEE, Conflicting
    key: string[]
    decidedBy?: 'llm' | 'rule'
  }
  final: {
    label: Label
    confidence: number
    stronger: StrongerSide
    reasoning: string
    key: string[]
    decidedBy?: FinalClaimVerdict['decided_by']
  }
  row: { reason: string; detail: string }
  tokens: number
  seconds: number
  error?: string
}

export interface RunSpec {
  slug: string
  text: string
  claimDate?: string | null
  source?: string
  ksClaimId?: number | null
  skipped: string[]
  claims: ClaimSpec[]
  cross?: { kind: string; claims: number[]; evidence: string[]; note: string }[]
  why: string
  strongest: string | null
  links?: string
  writtenBy?: 'llm' | 'template'
  citationIssues?: { key: string; where: string; problem: CitationProblem; blocking: boolean }[]
  /** Tokens and seconds outside the claim branches (Claim Finder, Main Judge, Writer). */
  overhead: { tokens: number; seconds: number }
  searchBackends: string[]
  createdAt: string
}

/** Deterministic hex string (FNV-1a), so fixture ids look like the real `ev_ab12...` ids. */
export function hex(input: string, length = 10): string {
  let out = ''
  for (let seed = 0; out.length < length; seed++) {
    let h = 0x811c9dc5 ^ seed
    for (let i = 0; i < input.length; i++) {
      h ^= input.charCodeAt(i)
      h = Math.imul(h, 0x01000193)
    }
    out += (h >>> 0).toString(16).padStart(8, '0')
  }
  return out.slice(0, length)
}

const BACKEND: Record<ToolName, string> = {
  web_search: 'tavily',
  wikipedia_search: 'wikipedia',
  scholar_search: 'semantic_scholar',
}

const EV_ID = /ev_[0-9a-f]{10}/g

function weightsOf(w: ClaimSpec['sub']['weights']): Record<Label, number> {
  return Object.fromEntries(LABELS.map((l, i) => [l, w[i]])) as Record<Label, number>
}

function topLabel(weights: Record<Label, number>): Label {
  return LABELS.reduce((best, l) => (weights[l] > weights[best] ? l : best), LABELS[0])
}

/** Turns whose searches actually ran (not closing turns, not the round a side conceded). */
function searchedTurns(spec: ClaimSpec): TurnSpec[] {
  return spec.turns.filter(
    (t) =>
      t.phase !== 'closing' && !(spec.stop === 'concede' && t.round > spec.roundsCompleted),
  )
}

export function buildRun(spec: RunSpec): CheckRun {
  const postId = `post_${hex(spec.slug)}`
  const runId = `graph_${spec.slug}`
  const ids: Record<string, string> = {}
  spec.claims.forEach((c) => c.evidence.forEach((e) => (ids[e.key] = `ev_${hex(spec.slug + e.key)}`)))
  const ref = (text: string) => text.replace(/@(e\d+)/g, (_, key: string) => ids[key] ?? key)
  const refIds = (keys: string[]) => keys.map((k) => ids[k]).filter(Boolean)

  const claims: Claim[] = spec.claims.map((c, rank) => ({
    claim_id: `clm_${hex(`${spec.slug}:${rank}`)}`,
    post_id: postId,
    text: c.text,
    original_span: c.span,
    claim_date: spec.claimDate ?? null,
    rank,
  }))

  const claimResults: ClaimResult[] = spec.claims.map((c, i) => {
    const claim = claims[i]
    const evidence: EvidenceQuote[] = c.evidence.map((e) => {
      const tool = e.tool ?? 'web_search'
      return {
        evidence_id: ids[e.key],
        claim_id: claim.claim_id,
        claim_text: claim.text,
        quote: e.quote,
        url: e.url,
        title: e.title,
        published_date: e.date ?? null,
        stance: e.stance,
        note: e.note,
        found_by: e.by,
        round: e.round,
        source_tool: tool,
        backend: e.backend ?? BACKEND[tool],
        query: e.query,
        rebuts: refIds(e.rebuts ?? []),
        verbatim: e.verbatim ?? true,
        run_id: runId,
        created_at: spec.createdAt,
      }
    })
    const searched = new Set(searchedTurns(c))
    const turns: DebateTurnRecord[] = c.turns.map((t) => ({
      side: t.side,
      round: t.round,
      phase: t.phase,
      argument: ref(t.argument),
      queries: (t.queries ?? []).map(([tool, query, purpose]) => ({ tool, query, purpose })),
      targets: refIds(t.targets ?? []),
      concede: t.concede ?? false,
      n_evidence_found: searched.has(t)
        ? c.evidence.filter((e) => e.by === t.side && e.round === t.round).length
        : 0,
    }))
    const weights = weightsOf(c.sub.weights)
    const top = topLabel(weights)
    const stronger = c.sub.stronger
    return {
      claim,
      debate: {
        claim_id: claim.claim_id,
        claim_text: claim.text,
        turns,
        evidence,
        stop_reason: c.stop,
        rounds_completed: c.roundsCompleted,
      },
      sub_verdict: {
        claim_id: claim.claim_id,
        claim_text: claim.text,
        evidence_review: c.evidence.map((e) => ({
          evidence_id: ids[e.key],
          relevance: e.review.relevance,
          stance: e.review.stance ?? e.stance,
          reliability: e.review.reliability,
          note: ref(e.review.note),
        })),
        stronger_side: stronger,
        reasoning: ref(c.sub.reasoning),
        weights,
        top_label: top,
        key_evidence_ids: refIds(c.sub.key),
        side_label_mismatch:
          (stronger === 'supporter' && top !== 'Supported') ||
          (stronger === 'skeptic' && top !== 'Refuted'),
        decided_by: c.sub.decidedBy ?? 'llm',
        stop_reason: c.stop,
      },
      tokens: c.tokens,
      seconds: c.seconds,
      error: c.error ?? null,
    }
  })

  const finals: FinalClaimVerdict[] = spec.claims.map((c, i) => {
    const sub = claimResults[i].sub_verdict
    return {
      claim_id: claims[i].claim_id,
      claim_text: claims[i].text,
      label: c.final.label,
      confidence: c.final.confidence,
      stronger_side: c.final.stronger,
      reasoning: ref(c.final.reasoning),
      key_evidence_ids: refIds(c.final.key),
      sub_judge_label: sub.top_label,
      overrode_sub_judge: c.final.label !== sub.top_label,
      decided_by: c.final.decidedBy ?? 'llm',
    }
  })

  const overall = overallLabel(finals.map((f) => f.label))
  const byId = new Map(claimResults.flatMap((r) => r.debate.evidence).map((e) => [e.evidence_id, e]))
  const strongestId = spec.strongest ? ids[spec.strongest] : null
  const rows = spec.claims.map((c, i) => {
    const reason = ref(c.row.reason)
    const cited = [...new Set(reason.match(EV_ID) ?? [])].filter((id) => byId.has(id))
    return {
      claim_id: claims[i].claim_id,
      claim_text: claims[i].text,
      label: finals[i].label,
      reason,
      evidence_ids: cited.length ? cited : finals[i].key_evidence_ids,
    }
  })
  const paragraphs = spec.claims.map(
    (c, i) => `Claim ${i + 1}: ${claims[i].text}\nVerdict: ${finals[i].label}.\n${ref(c.row.detail)}`,
  )
  if (spec.links) paragraphs.push(`Links between claims: ${ref(spec.links)}`)
  const fullReport = paragraphs.join('\n\n') || spec.why

  const report = {
    post_id: postId,
    overall_label: overall,
    headline: HEADLINE[overall],
    why: spec.why,
    strongest_source: strongestId ? (byId.get(strongestId)?.url ?? '') : '',
    strongest_evidence_id: strongestId,
    claim_rows: rows,
    full_report: fullReport,
    written_by: spec.writtenBy ?? (claims.length ? 'llm' : 'template'),
  } as const

  const issues = (spec.citationIssues ?? []).map((x) => ({
    evidence_id: ids[x.key] ?? x.key,
    where: x.where,
    problem: x.problem,
    blocking: x.blocking,
  }))
  const cited = new Set([
    ...rows.flatMap((r) => r.evidence_ids),
    ...(fullReport.match(EV_ID) ?? []),
    ...(strongestId ? [strongestId] : []),
  ])
  const citations = {
    passed: !issues.some((x) => x.blocking),
    n_cited: cited.size,
    issues,
    refetched: false,
  }

  // main_graph.gate_reasons()
  const reasons: string[] = []
  if (!citations.passed) {
    const problems = [...new Set(issues.filter((x) => x.blocking).map((x) => x.problem))].sort()
    reasons.push(`citation check failed: ${problems.join(', ')}`)
  }
  finals.forEach((f, i) => {
    if (f.confidence < BUDGETS.minConfidence)
      reasons.push(`claim ${i + 1}: low confidence (${f.confidence})`)
    if (f.overrode_sub_judge && BUDGETS.reviewOnOverride)
      reasons.push(
        `claim ${i + 1}: Main Judge changed the sub-judge's label (${f.sub_judge_label} -> ${f.label})`,
      )
  })
  claimResults.forEach((r, i) => {
    if (r.error) reasons.push(`claim ${i + 1}: its branch failed (${r.debate.stop_reason})`)
  })
  const deliver = reasons.length === 0

  const result: PostResult = {
    claims,
    skipped: spec.skipped,
    claim_results: claimResults,
    verdict: { post_id: postId, cross_claim: [], claims: finals },
    report,
    citations,
    gate: { deliver, reasons },
    review: null,
  }
  result.verdict.cross_claim = (spec.cross ?? []).map((x) => ({
    kind: x.kind,
    claim_ids: x.claims.map((n) => claims[n - 1].claim_id),
    evidence_ids: refIds(x.evidence),
    note: ref(x.note),
  }))

  const plainAnswer = [report.headline, report.why, report.strongest_source && `Source: ${report.strongest_source}`]
    .filter(Boolean)
    .join('\n')
  const reviewRequest: ReviewRequest | null = deliver
    ? null
    : {
        reasons,
        post: spec.text,
        overall_label: overall,
        plain_answer: plainAnswer,
        claims: finals.map((f) => ({
          claim_id: f.claim_id,
          claim: f.claim_text,
          label: f.label,
          confidence: f.confidence,
          reasoning: f.reasoning,
        })),
      }

  const allSearched = spec.claims.flatMap((c) => searchedTurns(c))
  const searches = allSearched.reduce((n, t) => n + (t.queries?.length ?? 0), 0)
  const llmCalls =
    1 + // Claim Finder
    spec.claims.reduce((n, c) => n + c.turns.length + (c.sub.decidedBy === 'rule' ? 0 : 1), 0) +
    searches + // one Evidence Reader call per search
    (finals.some((f) => f.decided_by === 'llm') ? 1 : 0) +
    (report.written_by === 'llm' ? 1 : 0)
  const tokens = spec.overhead.tokens + spec.claims.reduce((n, c) => n + c.tokens, 0)
  const stats: RunStats = {
    seconds: Math.round(spec.overhead.seconds + Math.max(0, ...spec.claims.map((c) => c.seconds))),
    tokens,
    input_tokens: Math.round(tokens * 0.83),
    output_tokens: tokens - Math.round(tokens * 0.83),
    llm_calls: llmCalls,
    searches,
    search_backends: spec.searchBackends,
    model: MOCK_MODEL,
  }

  const finishedAt = new Date(new Date(spec.createdAt).getTime() + stats.seconds * 1000)
  return {
    id: runId,
    post: {
      post_id: postId,
      text: spec.text,
      claim_date: spec.claimDate ?? null,
      source: spec.source ?? 'live',
      ks_claim_id: spec.ksClaimId ?? null,
    },
    status: deliver ? 'delivered' : 'needs_review',
    created_at: spec.createdAt,
    finished_at: deliver ? finishedAt.toISOString() : null,
    claims,
    result,
    review_request: reviewRequest,
    stats,
    error: null,
    demo: true,
  }
}

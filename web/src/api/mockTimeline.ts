/**
 * Turns a finished CheckRun back into the progress events the real pipeline would have
 * written while producing it (node_start / node_end from @traced, debate_turn, tool_call,
 * sub_judge, ...), each with a time offset. The mock plays these back to fake a live run.
 */
import type { CheckRun, ClaimResult, ProgressEvent } from './types'

export interface Timed {
  at: number // ms after the run started
  event: Omit<ProgressEvent, 'ts' | 'run_id'>
}

const ROUND_MS = 2600
const CLOSING_MS = 1200
const JUDGE_MS = 1100

export function timelineFor(run: CheckRun): Timed[] {
  const result = run.result
  if (!result) return []
  const out: Timed[] = []
  const push = (at: number, event: string, agent: string, data: Record<string, unknown> = {}, extra: Partial<ProgressEvent> = {}) =>
    out.push({ at, event: { event, agent, status: 'ok', data, ...extra } })

  push(0, 'node_start', 'find_claims')
  push(1500, 'llm_call', 'claim_finder', {}, { latency_ms: 1420, model: run.stats?.model, input_tokens: 820, output_tokens: 240 })
  push(1600, 'claims_found', 'claim_finder', {
    n_claims: result.claims.length,
    n_dropped_over_limit: 0,
    skipped: result.skipped,
  })
  push(1650, 'claims', 'api', { claims: result.claims })
  push(1700, 'node_end', 'find_claims', {}, { latency_ms: 1700 })

  let t = 1900
  if (result.claims.length) {
    const ends = result.claim_results.map((r, i) => claimTimeline(r, 1900 + i * 350, push))
    t = Math.max(...ends) + 200
    push(t, 'node_start', 'main_judge')
    t += 1800
    push(t, 'main_judge', 'main_judge', {
      labels: Object.fromEntries(result.verdict.claims.map((c) => [c.claim_id, c.label])),
      confidence: Object.fromEntries(result.verdict.claims.map((c) => [c.claim_id, c.confidence])),
      n_cross_claim: result.verdict.cross_claim.length,
    })
    push(t + 20, 'node_end', 'main_judge', {}, { latency_ms: 1800 })
    t += 200
  }

  push(t, 'node_start', 'report')
  t += result.report.written_by === 'llm' ? 1500 : 300
  push(t, 'report', 'writer', {
    overall_label: result.report.overall_label,
    written_by: result.report.written_by,
    strongest_evidence_id: result.report.strongest_evidence_id,
  })
  push(t + 20, 'node_end', 'report')
  t += 150

  push(t, 'node_start', 'citation_check')
  t += 400
  push(t, 'citation_check', 'citation_check', {
    passed: result.citations.passed,
    n_cited: result.citations.n_cited,
    issues: result.citations.issues,
  }, { status: result.citations.passed ? 'ok' : 'error' })
  push(t + 20, 'node_end', 'citation_check')
  t += 150

  push(t, 'node_start', 'gate')
  t += 200
  push(t, 'gate', 'gate', { deliver: result.gate.deliver, reasons: result.gate.reasons, reviewed: false })
  push(t + 20, 'node_end', 'gate')
  t += 150

  if (result.gate.deliver) {
    push(t, 'node_start', 'deliver')
    push(t + 50, 'post_summary', 'graph', {
      status_final: 'delivered',
      overall_label: result.report.overall_label,
      labels: result.verdict.claims.map((c) => c.label),
      n_claims: result.claims.length,
      tokens: run.stats?.tokens,
      llm_calls: run.stats?.llm_calls,
    })
    push(t + 80, 'node_end', 'deliver')
    push(t + 120, 'run_status', 'api', { status: 'delivered' })
  } else {
    push(t, 'node_start', 'human_review')
    push(t + 50, 'interrupt', 'human_review', { reasons: result.gate.reasons })
    push(t + 80, 'node_end', 'human_review', { outcome: 'interrupt' })
    push(t + 120, 'run_status', 'api', { status: 'needs_review' })
  }
  return out.sort((a, b) => a.at - b.at)
}

/** One claim branch: rounds of debate turns + searches, closing turns, sub-judge. */
function claimTimeline(
  r: ClaimResult,
  start: number,
  push: (at: number, event: string, agent: string, data?: Record<string, unknown>, extra?: Partial<ProgressEvent>) => void,
): number {
  const claim_id = r.claim.claim_id
  const { turns, evidence, stop_reason, rounds_completed } = r.debate
  let t = start
  push(t, 'node_start', 'check_claim', { claim_id })
  const lastRound = Math.max(1, ...turns.map((x) => x.round))
  for (let round = 1; round <= lastRound; round++) {
    const planned = turns.filter((x) => x.round === round && x.phase !== 'closing')
    if (!planned.length) continue
    push(t, 'node_start', 'start_round', { claim_id, round })
    planned.forEach((turn, k) =>
      push(t + 800 + k * 250, 'debate_turn', turn.side, {
        claim_id,
        round,
        phase: turn.phase,
        queries: turn.queries.map((q) => `${q.tool}:${q.query}`),
        targets: turn.targets,
        concede: turn.concede,
      }),
    )
    const conceded = stop_reason === 'concede' && round > rounds_completed
    if (conceded) {
      t += 1200
      break
    }
    let k = 0
    for (const turn of planned) {
      for (const q of turn.queries) {
        const kept = evidence.filter((e) => e.found_by === turn.side && e.round === round && e.query === q.query)
        push(t + 1400 + k * 350, 'tool_call', turn.side, {
          tool: q.tool,
          claim_id,
          round,
          query: q.query,
          backend: kept[0]?.backend ?? (q.tool === 'wikipedia_search' ? 'wikipedia' : q.tool === 'scholar_search' ? 'semantic_scholar' : 'tavily'),
          n_kept: kept.length,
          kept_urls: kept.map((e) => e.url),
        }, { latency_ms: 900 + k * 110 })
        k++
      }
    }
    t += ROUND_MS
    if (stop_reason === 'no_evidence' && round >= rounds_completed) break
  }
  if (stop_reason === 'max_rounds') {
    const closing = turns.filter((x) => x.phase === 'closing')
    closing.forEach((turn, k) =>
      push(t + 700 + k * 200, 'debate_turn', turn.side, { claim_id, round: turn.round, phase: 'closing', queries: [], targets: [], concede: false }),
    )
    t += CLOSING_MS
  }
  push(t, 'node_start', 'sub_judge', { claim_id })
  const v = r.sub_verdict
  t += v.decided_by === 'llm' ? JUDGE_MS : 100
  push(t, 'sub_judge', 'sub_judge', {
    claim_id,
    decided_by: v.decided_by,
    stop_reason: v.stop_reason,
    stronger_side: v.stronger_side,
    weights: v.weights,
    top_label: v.top_label,
  })
  push(t + 20, 'node_end', 'sub_judge', { claim_id })
  push(t + 40, 'node_end', 'check_claim', { claim_id })
  return t + 40
}

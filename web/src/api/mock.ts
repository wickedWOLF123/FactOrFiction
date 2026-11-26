/**
 * In-browser stand-in for the Python API. Runs are kept in localStorage; a new check plays
 * back a fixture as live progress events (see mockTimeline.ts), then stores the result.
 */
import { HEADLINE, overallLabel } from '../lib/rules'
import type { Api } from './client'
import { buildRun } from './fixtures/build'
import { genericSpec, matchExample, seedRuns } from './fixtures'
import { timelineFor } from './mockTimeline'
import type { CheckRun, HumanReview, NewCheck, ProgressEvent } from './types'

const STORAGE_KEY = 'isthisreal.demo.v1'
const SPEED = Math.max(0.1, Number(import.meta.env.VITE_MOCK_SPEED) || 1)

const clone = <T>(value: T): T => structuredClone(value)
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

const eventLog = new Map<string, ProgressEvent[]>()
const listeners = new Map<string, Set<(event: ProgressEvent) => void>>()

// Loaded on first use, so real mode never touches localStorage.
let loaded: CheckRun[] | null = null
function store(): CheckRun[] {
  if (!loaded) {
    loaded = load()
    // A refresh in the middle of a run loses its timers: start those runs again.
    for (const run of loaded.filter((r) => r.status === 'running')) {
      play(run, finalFor({ text: run.post.text, claim_date: run.post.claim_date }, run.id, run.created_at))
    }
  }
  return loaded
}

function load(): CheckRun[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) return JSON.parse(raw) as CheckRun[]
  } catch {
    // unreadable storage: start over
  }
  const seeded = seedRuns()
  localStorage.setItem(STORAGE_KEY, JSON.stringify(seeded))
  return seeded
}

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(store()))
}

function upsert(run: CheckRun) {
  const runs = store()
  const i = runs.findIndex((r) => r.id === run.id)
  if (i >= 0) runs[i] = run
  else runs.unshift(run)
  save()
}

function find(id: string): CheckRun {
  const run = store().find((r) => r.id === id)
  if (!run) throw new Error(`No check with id ${id}`)
  return run
}

/** The finished run the mock will reveal for this post. */
function finalFor(input: NewCheck, id: string, createdAt: string): CheckRun {
  const example = matchExample(input.text)
  const spec = example
    ? { ...example.make(createdAt), text: input.text, claimDate: input.claim_date ?? example.date ?? null }
    : genericSpec(input.text, input.claim_date, createdAt)
  return { ...buildRun(spec), id }
}

function emit(id: string, event: Omit<ProgressEvent, 'ts' | 'run_id'>) {
  const full: ProgressEvent = { ...event, ts: new Date().toISOString(), run_id: id }
  const log = eventLog.get(id) ?? []
  log.push(full)
  eventLog.set(id, log)
  listeners.get(id)?.forEach((fn) => fn(full))
}

function play(running: CheckRun, final: CheckRun) {
  eventLog.set(running.id, [])
  for (const { at, event } of timelineFor(final)) {
    setTimeout(() => {
      const current = store().find((r) => r.id === running.id)
      if (!current) return // demo was reset
      if (event.event === 'claims') {
        upsert({ ...current, claims: final.claims })
      }
      if (event.event === 'run_status') {
        // store the result before telling listeners, so their refetch sees it
        upsert({ ...final, created_at: running.created_at })
      }
      emit(running.id, event)
    }, at / SPEED)
  }
}

function applyReview(run: CheckRun, review: HumanReview): CheckRun {
  const result = clone(run.result!)
  const now = new Date().toISOString()
  result.review = review
  const known = new Set(result.verdict.claims.map((c) => c.claim_id))
  const changes = Object.fromEntries(
    Object.entries(review.labels).filter(
      ([id, label]) => known.has(id) && result.verdict.claims.find((c) => c.claim_id === id)?.label !== label,
    ),
  )
  if (review.action === 'reject') {
    return { ...run, status: 'rejected', result, finished_at: now, review_request: null }
  }
  if (review.action === 'edit' && Object.keys(changes).length) {
    const note = review.note.trim()
    result.verdict.claims = result.verdict.claims.map((c) =>
      c.claim_id in changes
        ? {
            ...c,
            label: changes[c.claim_id],
            confidence: 100,
            decided_by: 'human',
            overrode_sub_judge: changes[c.claim_id] !== c.sub_judge_label,
            reasoning: `Set by a human reviewer. ${note}`.trim(),
          }
        : c,
    )
    // The real pipeline runs the Writer again here; the mock only patches the text.
    const overall = overallLabel(result.verdict.claims.map((c) => c.label))
    const report = result.report
    report.claim_rows = report.claim_rows.map((row) =>
      row.claim_id in changes
        ? { ...row, label: changes[row.claim_id], reason: `A fact-checker set this to ${changes[row.claim_id]}. ${note}`.trim() }
        : row,
    )
    if (overall !== report.overall_label) {
      report.why = `A fact-checker reviewed this post and changed the verdict. ${note}`.trim()
    }
    report.overall_label = overall
    report.headline = HEADLINE[overall]
    report.full_report = result.verdict.claims
      .map((c, i) => `Claim ${i + 1}: ${c.claim_text}\nVerdict: ${c.label}.\n${c.reasoning}`)
      .join('\n\n')
  }
  return { ...run, status: 'delivered_after_review', result, finished_at: now, review_request: null }
}

export const mockApi: Api = {
  async listChecks() {
    await wait(120)
    return clone(store()).sort((a, b) => b.created_at.localeCompare(a.created_at))
  },

  async getCheck(id) {
    await wait(80)
    return clone(find(id))
  },

  async createCheck(input) {
    const createdAt = new Date().toISOString()
    const id = `run_${Date.now().toString(36)}`
    const final = finalFor(input, id, createdAt)
    const running: CheckRun = {
      ...final,
      status: 'running',
      finished_at: null,
      claims: [],
      result: null,
      review_request: null,
      stats: null,
    }
    upsert(running)
    play(running, final)
    await wait(300)
    return clone(running)
  },

  async submitReview(id, review) {
    const run = find(id)
    if (run.status !== 'needs_review' || !run.result) throw new Error('This check is not waiting for review.')
    await wait(900)
    const updated = applyReview(run, review)
    upsert(updated)
    emit(id, { event: 'resume', agent: 'human_review', status: 'ok', data: { action: review.action, reviewer: review.reviewer, changed: review.labels, note: review.note } })
    emit(id, { event: 'run_status', agent: 'api', status: 'ok', data: { status: updated.status } })
    return clone(updated)
  },

  async listEvents(id) {
    const live = eventLog.get(id)
    if (live?.length) return clone(live)
    const run = find(id)
    const timeline = timelineFor(run)
    const span = timeline.at(-1)?.at || 1
    const seconds = run.stats?.seconds ?? span / 1000
    const start = new Date(run.created_at).getTime()
    // stretch the demo timeline over the run's recorded duration
    return timeline.map(({ at, event }) => ({
      ...event,
      run_id: id,
      ts: new Date(start + (at / span) * seconds * 1000).toISOString(),
    }))
  },

  watchCheck(id, onEvent) {
    const set = listeners.get(id) ?? new Set()
    listeners.set(id, set)
    for (const event of eventLog.get(id) ?? []) onEvent(event)
    set.add(onEvent)
    return () => set.delete(onEvent)
  },
}

/** Mock mode only: forget all checks and restore the example history. */
export function resetDemo() {
  loaded = seedRuns()
  eventLog.clear()
  save()
}

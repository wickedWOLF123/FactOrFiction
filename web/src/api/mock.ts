/**
 * Demo mode: stands in for the Python API by replaying recorded checks (api/recorded). It
 * never checks anything itself, so it refuses any message without a recording.
 * Runs are kept in localStorage.
 */
import { HEADLINE, overallLabel } from '../lib/rules'
import type { Api } from './client'
import { EXAMPLES, findExample } from './examples'
import type { Recording } from './recorded'
import type { CheckRun, CheckSummary, HumanReview, ProgressEvent } from './types'

const STORAGE_KEY = 'isthisreal.demo.v2'
const OLD_KEYS = ['isthisreal.demo.v1']
const SPEED = Math.max(0.1, Number(import.meta.env.VITE_MOCK_SPEED) || 1)
const REPLAY_MS = 15_000

export const DEMO_ONLY =
  'Demo mode cannot check new messages: it only replays recorded checks. Pick one of the examples below, or start the real backend (see web/README.md).'

export const DEMO_NO_UPLOADS =
  'Demo mode cannot read images or recordings: it only replays recorded checks. Start the real backend to check a screenshot or an audio clip (see web/README.md).'

const clone = <T>(value: T): T => structuredClone(value)
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

const eventLog = new Map<string, ProgressEvent[]>()
const listeners = new Map<string, Set<(event: ProgressEvent) => void>>()

let recordings: Record<string, Recording> = {}
let runs: CheckRun[] = []
let ready: Promise<void> | null = null

/** Loads the recordings and the saved runs, once, on first use. */
function load(): Promise<void> {
  ready ??= import('./recorded').then(({ RECORDINGS }) => {
    recordings = RECORDINGS
    OLD_KEYS.forEach((key) => localStorage.removeItem(key))
    runs = saved() ?? seed()
    save()
    // A refresh in the middle of a replay loses its timers: start those again.
    runs.filter((r) => r.status === 'running').forEach(replay)
  })
  return ready
}

function saved(): CheckRun[] | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? (JSON.parse(raw) as CheckRun[]) : null
  } catch {
    return null // unreadable storage: start over
  }
}

/** The history a new visitor sees: each recording, at the time it was really made. */
function seed(): CheckRun[] {
  return EXAMPLES.map(({ slug }) => asRun(slug, `demo_${slug}`, recordings[slug].check.created_at))
}

function asRun(slug: string, id: string, createdAt: string): CheckRun {
  const { check } = recordings[slug]
  return { ...clone(check), id, created_at: createdAt, recorded_at: check.created_at }
}

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(runs))
}

function upsert(run: CheckRun) {
  const i = runs.findIndex((r) => r.id === run.id)
  if (i >= 0) runs[i] = run
  else runs.unshift(run)
  save()
}

function find(id: string): CheckRun {
  const run = runs.find((r) => r.id === id)
  if (!run) throw new Error('There is no check with this id.')
  return run
}

function recordingOf(run: CheckRun): { slug: string; recording: Recording } {
  const slug = findExample(run.post.text)?.slug ?? ''
  if (!recordings[slug]) throw new Error('There is no recording of this check.')
  return { slug, recording: recordings[slug] }
}

function emit(id: string, event: ProgressEvent) {
  const log = eventLog.get(id) ?? []
  log.push(event)
  eventLog.set(id, log)
  listeners.get(id)?.forEach((fn) => fn(event))
}

/** Plays the recorded events back with their real order and rhythm, squeezed into 15 s. */
function replay(run: CheckRun) {
  const { slug, recording } = recordingOf(run)
  const start = new Date(recording.events[0].ts).getTime()
  const span = new Date(recording.events.at(-1)!.ts).getTime() - start || 1
  const scale = Math.min(1, REPLAY_MS / span) / SPEED
  eventLog.set(run.id, [])
  for (const event of recording.events) {
    setTimeout(
      () => {
        const current = runs.find((r) => r.id === run.id)
        if (!current) return // the demo was reset
        if (event.event === 'claims') upsert({ ...current, claims: recording.check.claims })
        // store the result before telling listeners, so their refetch sees it
        if (event.event === 'run_status') upsert(asRun(slug, run.id, run.created_at))
        emit(run.id, { ...event, run_id: run.id })
      },
      (new Date(event.ts).getTime() - start) * scale,
    )
  }
}

/**
 * A reviewer's decision on a recorded check. The real pipeline has the Writer rewrite the
 * report after a label change; the demo can only swap the labels and say so.
 */
function applyReview(run: CheckRun, review: HumanReview): CheckRun {
  const result = clone(run.result!)
  result.review = review
  const done = { ...run, result, finished_at: new Date().toISOString(), review_request: null }
  if (review.action === 'reject') return { ...done, status: 'rejected' }

  const changed = (id: string, label: string) => review.labels[id] !== undefined && review.labels[id] !== label
  if (review.action === 'edit') {
    const { report, verdict } = result
    const before = report.overall_label
    verdict.claims = verdict.claims.map((c) =>
      changed(c.claim_id, c.label)
        ? {
            ...c,
            label: review.labels[c.claim_id],
            confidence: 100,
            decided_by: 'human',
            overrode_sub_judge: review.labels[c.claim_id] !== c.sub_judge_label,
            reasoning: `Set by a human reviewer. ${review.note}`.trim(),
          }
        : c,
    )
    report.claim_rows = report.claim_rows.map((row) =>
      changed(row.claim_id, row.label)
        ? { ...row, label: review.labels[row.claim_id], reason: 'A reviewer changed this label. Demo mode does not rewrite the explanation.' }
        : row,
    )
    report.overall_label = overallLabel(verdict.claims.map((c) => c.label))
    report.headline = HEADLINE[report.overall_label]
    if (report.overall_label !== before) report.why = 'A reviewer changed this answer. Demo mode does not rewrite the explanation.'
    report.full_report = verdict.claims
      .map((c, i) => `Claim ${i + 1}: ${c.claim_text}\nVerdict: ${c.label}.\n${c.reasoning}`)
      .join('\n\n')
  }
  return { ...done, status: 'delivered_after_review' }
}

function summarize(run: CheckRun): CheckSummary {
  return {
    id: run.id,
    post: run.post,
    status: run.status,
    created_at: run.created_at,
    finished_at: run.finished_at,
    n_claims: run.claims.length,
    overall_label: run.result?.report.overall_label ?? null,
    reasons: run.review_request?.reasons ?? [],
    error: run.error,
  }
}

export const mockApi: Api = {
  async health() {
    return { ok: true, problem: null, model: '', web_search_key: false, langsmith: false }
  },

  async listChecks() {
    await load()
    return runs.map(summarize).sort((a, b) => b.created_at.localeCompare(a.created_at))
  },

  async getCheck(id) {
    await load()
    return clone(find(id))
  },

  async createCheck(input) {
    await load()
    if (input.files?.length) throw new Error(DEMO_NO_UPLOADS)
    const example = findExample(input.text)
    if (!example || input.claim_date) throw new Error(DEMO_ONLY)
    const run: CheckRun = {
      ...asRun(example.slug, `run_${Date.now().toString(36)}`, new Date().toISOString()),
      status: 'running',
      finished_at: null,
      claims: [],
      result: null,
      review_request: null,
      stats: null,
    }
    upsert(run)
    replay(run)
    await wait(300)
    return clone(run)
  },

  async submitReview(id, review) {
    await load()
    const run = find(id)
    if (run.status !== 'needs_review' || !run.result) throw new Error('This check is not waiting for review (any more).')
    await wait(600)
    const updated = applyReview(run, review)
    upsert(updated)
    return clone(updated)
  },

  async startBaseline() {
    throw new Error('Demo mode replays recorded checks, so it cannot run the single agent.')
  },

  async listEvents(id) {
    await load()
    return clone(eventLog.get(id) ?? recordingOf(find(id)).recording.events)
  },

  watchCheck(id, onEvent) {
    let stopped = false
    const listen = (event: ProgressEvent) => !stopped && onEvent(event)
    const set = listeners.get(id) ?? new Set()
    listeners.set(id, set)
    for (const event of eventLog.get(id) ?? []) listen(event)
    set.add(listen)
    return () => {
      stopped = true
      set.delete(listen)
    }
  },
}

/** Forget all demo checks and reviews, and start again from the recordings. */
export async function resetDemo() {
  await load()
  runs = seed()
  eventLog.clear()
  save()
}
